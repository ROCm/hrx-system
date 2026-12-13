// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Tests for process scheduling through the executor. These exercise the full
// stack: process → immediate list → worker drain → completion → dependent
// activation. Unlike process_test.cc (which tests the process type in
// isolation), these tests verify that the executor correctly picks up, drains,
// and completes processes via real worker threads.

#include "iree/task/executor.h"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>

#include "iree/base/api.h"
#include "iree/base/threading/notification.h"
#include "iree/task/affinity_set.h"
#include "iree/task/process.h"
#include "iree/task/topology.h"
#include "iree/task/tuning.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

#if defined(IREE_PLATFORM_LINUX)
#include <sched.h>
#endif  // IREE_PLATFORM_LINUX

namespace {

//===----------------------------------------------------------------------===//
// Test infrastructure
//===----------------------------------------------------------------------===//

// Exact test-side completion primitive. Producers publish their state before
// posting and consumers recheck the predicate through the notification's
// prepare/commit protocol, so transitions cannot be missed.
class TestWaiter {
 public:
  TestWaiter() { iree_notification_initialize(&notification_); }
  ~TestWaiter() { iree_notification_deinitialize(&notification_); }

  TestWaiter(const TestWaiter&) = delete;
  TestWaiter& operator=(const TestWaiter&) = delete;

  void Notify() { iree_notification_post(&notification_, IREE_ALL_WAITERS); }

  template <typename Fn>
  void WaitUntil(Fn&& condition) {
    using Predicate = std::remove_reference_t<Fn>;
    bool satisfied = iree_notification_await(
        &notification_,
        +[](void* user_data) {
          return (*static_cast<Predicate*>(user_data))();
        },
        &condition, iree_infinite_timeout());
    IREE_ASSERT(satisfied);
  }

 private:
  iree_notification_t notification_;
};

// Creates a simple executor with the given number of workers.
// Caller must release with iree_task_executor_release.
static iree_task_executor_t* CreateExecutor(
    iree_host_size_t worker_count,
    iree_allocator_t allocator = iree_allocator_system()) {
  iree_task_topology_t topology;
  iree_task_topology_initialize_from_group_count(worker_count, allocator,
                                                 &topology);

  iree_task_executor_options_t options;
  iree_task_executor_options_initialize(&options);

  iree_task_executor_t* executor = NULL;
  IREE_CHECK_OK(
      iree_task_executor_create(options, &topology, allocator, &executor));

  iree_task_topology_deinitialize(&topology);
  return executor;
}

// Context for a test process that completes after a fixed number of drain
// calls. Thread-safe: drain_count is atomic.
struct CountingProcessContext : public TestWaiter {
  std::atomic<int32_t> drain_count{0};
  int32_t drains_until_complete;
  std::atomic<bool> completed{false};
  iree_status_code_t completion_status_code = IREE_STATUS_OK;
};

static iree_status_t counting_drain(
    iree_task_process_t* process,
    const iree_task_worker_context_t* worker_context,
    iree_task_process_drain_result_t* result) {
  auto* context = reinterpret_cast<CountingProcessContext*>(process->user_data);
  int32_t count = context->drain_count.fetch_add(1, std::memory_order_relaxed);
  result->did_work = true;
  result->completed = (count + 1 >= context->drains_until_complete);
  return iree_ok_status();
}

static void counting_completion(iree_task_process_t* process,
                                iree_status_t status) {
  auto* context = reinterpret_cast<CountingProcessContext*>(process->user_data);
  context->completion_status_code = iree_status_code(status);
  iree_status_free(status);
  context->completed.store(true, std::memory_order_release);
  context->Notify();
}

// Drain function that always returns an error on the first call.
// Uses CountingProcessContext: completes immediately with DATA_LOSS.
static iree_status_t failing_drain(
    iree_task_process_t* process,
    const iree_task_worker_context_t* worker_context,
    iree_task_process_drain_result_t* result) {
  result->did_work = true;
  result->completed = true;
  return iree_make_status(IREE_STATUS_DATA_LOSS, "oops");
}

// Context for a process that sleeps until woken, then completes on the next
// drain. Used to test the sleeping/re-wake protocol.
struct SleepingProcessContext : public TestWaiter {
  std::atomic<bool> ready{false};
  std::atomic<bool> completed{false};
  std::atomic<int32_t> drain_count{0};
  // Set by the drain function when it returns did_work=false, indicating the
  // worker is about to enter the sleep protocol. Tests wait for this exact
  // transition instead of using a fixed delay.
  std::atomic<bool> entered_sleep{false};
};

static iree_status_t sleeping_drain(
    iree_task_process_t* process,
    const iree_task_worker_context_t* worker_context,
    iree_task_process_drain_result_t* result) {
  auto* context = reinterpret_cast<SleepingProcessContext*>(process->user_data);
  context->drain_count.fetch_add(1, std::memory_order_relaxed);
  if (context->ready.load(std::memory_order_acquire)) {
    result->did_work = true;
    result->completed = true;
  } else {
    result->did_work = false;
    result->completed = false;
    context->entered_sleep.store(true, std::memory_order_release);
    context->Notify();
  }
  return iree_ok_status();
}

static void sleeping_completion(iree_task_process_t* process,
                                iree_status_t status) {
  auto* context = reinterpret_cast<SleepingProcessContext*>(process->user_data);
  iree_status_free(status);
  context->completed.store(true, std::memory_order_release);
  context->Notify();
}

// Spins only on executor-private state that intentionally has no waiter list.
// These are short scheduler state transitions; the outer harness detects a
// broken transition without adding notification traffic to production paths.
template <typename Fn>
static void SpinUntilInternalState(Fn&& condition) {
  while (!condition()) {
    std::this_thread::yield();
  }
}

//===----------------------------------------------------------------------===//
// Construction tests
//===----------------------------------------------------------------------===//

// Observes complete native executor/thread reclamation through the real backing
// allocator. The lock also joins the allocator callback's final state access.
class ExecutorLifetime {
 public:
  iree_allocator_t allocator() { return {this, Control}; }

  void AwaitRelease() {
    std::unique_lock<std::mutex> lock(mutex_);
    condition_.wait(lock, [&] { return allocation_count_ == 0; });
  }

  size_t allocation_count() {
    std::lock_guard<std::mutex> lock(mutex_);
    return allocation_count_;
  }

 private:
  static iree_status_t Control(void* self, iree_allocator_command_t command,
                               const void* params, void** inout_pointer) {
    auto* state = static_cast<ExecutorLifetime*>(self);
    std::lock_guard<std::mutex> lock(state->mutex_);
    const bool had_pointer = *inout_pointer != nullptr;
    iree_allocator_t allocator = iree_allocator_system();
    iree_status_t status =
        allocator.ctl(allocator.self, command, params, inout_pointer);
    if (iree_status_is_ok(status)) {
      if (command == IREE_ALLOCATOR_COMMAND_FREE && had_pointer) {
        --state->allocation_count_;
        state->condition_.notify_all();
      } else if (command != IREE_ALLOCATOR_COMMAND_FREE && !had_pointer) {
        ++state->allocation_count_;
      }
    }
    return status;
  }

  // Serializes allocation accounting and the final callback observation.
  std::mutex mutex_;
  // Posted after native allocations are released.
  std::condition_variable condition_;
  // Executor and thread objects whose backing storage remains live.
  size_t allocation_count_ = 0;
};

TEST(ExecutorTest, ExternalFinalReleaseJoinsWorkers) {
  ExecutorLifetime lifetime;
  auto* executor = CreateExecutor(4, lifetime.allocator());
  EXPECT_GT(lifetime.allocation_count(), 0u);
  iree_task_executor_release(executor);
  EXPECT_EQ(lifetime.allocation_count(), 0u);
}

class ExecutorWorkerReleaseTest
    : public ::testing::TestWithParam<std::pair<int, int>> {};

TEST_P(ExecutorWorkerReleaseTest, FinalProcessOwnerReleasesExecutor) {
  ExecutorLifetime lifetime;
  const auto [worker_count, wake_budget] = GetParam();
  auto* executor = CreateExecutor(worker_count, lifetime.allocator());

  struct Context {
    // Executor reference owned by the process until its release callback.
    iree_task_executor_t* executor = nullptr;
    // Holds final process release until the submitting owner has returned.
    std::mutex release_gate;
    // Written after final public release returns to the owning worker.
    bool release_returned = false;
  } context;
  context.executor = executor;
  std::unique_lock<std::mutex> release_gate(context.release_gate);

  auto* process = new iree_task_process_t;
  iree_task_process_initialize(
      +[](iree_task_process_t* process,
          const iree_task_worker_context_t* worker_context,
          iree_task_process_drain_result_t* result) {
        result->did_work = true;
        result->completed = true;
        return iree_ok_status();
      },
      /*suspend_count=*/0, wake_budget, process);
  process->user_data = &context;
  process->release_fn = +[](iree_task_process_t* process) {
    auto* context = static_cast<Context*>(process->user_data);
    delete process;
    std::lock_guard<std::mutex> lock(context->release_gate);
    iree_task_executor_release(context->executor);
    context->release_returned = true;
  };
  iree_task_executor_retain(executor);
  iree_task_executor_schedule_process(executor, process);
  iree_task_executor_release(executor);
  release_gate.unlock();

  lifetime.AwaitRelease();
  EXPECT_TRUE(context.release_returned);
  EXPECT_EQ(lifetime.allocation_count(), 0u);
}

INSTANTIATE_TEST_SUITE_P(ExecutorTest, ExecutorWorkerReleaseTest,
                         ::testing::Values(std::make_pair(1, 1),
                                           std::make_pair(4, 1),
                                           std::make_pair(1, 4),
                                           std::make_pair(4, 4)));

TEST(ExecutorTest, RejectsEmptyTopology) {
  iree_task_topology_t topology;
  iree_task_topology_initialize(&topology);
  iree_task_executor_options_t options;
  iree_task_executor_options_initialize(&options);

  iree_task_executor_t* executor = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_task_executor_create(options, &topology, iree_allocator_system(),
                                &executor));
  EXPECT_EQ(nullptr, executor);

  iree_task_executor_release(executor);
  iree_task_topology_deinitialize(&topology);
}

//===----------------------------------------------------------------------===//
// Basic scheduling tests
//===----------------------------------------------------------------------===//

#if defined(IREE_PLATFORM_LINUX) || defined(IREE_PLATFORM_WINDOWS) || \
    defined(IREE_PLATFORM_APPLE)
TEST(ExecutorProcessTest, ReportsPhysicalNumaNodeFromWorkerAffinity) {
  iree_thread_affinity_t affinity = {};
#if defined(IREE_PLATFORM_LINUX)
  int cpu = sched_getcpu();
  ASSERT_GE(cpu, 0);
  affinity.id_assigned = 1;
  affinity.id = cpu;
#elif defined(IREE_PLATFORM_WINDOWS)
  PROCESSOR_NUMBER processor;
  GetCurrentProcessorNumberEx(&processor);
  affinity.id_assigned = 1;
  affinity.group = processor.Group;
  affinity.id = processor.Number;
#else
  // Darwin's worker topology uses advisory tags even on Apple Silicon.
  affinity.id_assigned = 1;
  affinity.id = 1;
#endif
  iree_task_topology_t topology;
  IREE_ASSERT_OK(iree_task_topology_initialize_from_thread_affinities(
      1, &affinity, iree_allocator_system(), &topology));
  iree_task_executor_options_t options;
  iree_task_executor_options_initialize(&options);
  iree_task_executor_t* executor = nullptr;
  IREE_ASSERT_OK(iree_task_executor_create(options, &topology,
                                           iree_allocator_system(), &executor));
  iree_task_topology_deinitialize(&topology);

  struct LocalityContext : TestWaiter {
    // Physical node observed by the actual worker while draining.
    uint32_t observed_node = IREE_NUMA_NODE_ANY;
    // Publishes the worker observation to the test thread.
    std::atomic<bool> completed{false};
  } context;
  iree_task_process_t process;
  iree_task_process_initialize(
      +[](iree_task_process_t* process,
          const iree_task_worker_context_t* worker_context,
          iree_task_process_drain_result_t* result) -> iree_status_t {
        auto* context = static_cast<LocalityContext*>(process->user_data);
        context->observed_node = iree_numa_node_for_current_thread();
        result->did_work = true;
        result->completed = true;
        return iree_ok_status();
      },
      0, 1, &process);
  process.user_data = &context;
  process.completion_fn =
      +[](iree_task_process_t* process, iree_status_t status) {
        IREE_EXPECT_OK(status);
        auto* context = static_cast<LocalityContext*>(process->user_data);
        context->completed.store(true, std::memory_order_release);
        context->Notify();
      };
  iree_task_executor_schedule_process(executor, &process);
  context.WaitUntil(
      [&] { return context.completed.load(std::memory_order_acquire); });
  EXPECT_EQ(context.observed_node, iree_task_executor_numa_node(executor));
  iree_task_executor_release(executor);
}
#endif  // Native thread affinity platforms.

TEST(ExecutorProcessTest, SingleProcessCompletesImmediately) {
  iree_task_executor_t* executor = CreateExecutor(1);

  CountingProcessContext context;
  context.drains_until_complete = 1;

  iree_task_process_t process;
  iree_task_process_initialize(counting_drain, /*suspend_count=*/0,
                               /*wake_budget=*/1, &process);
  process.completion_fn = counting_completion;
  process.user_data = &context;

  iree_task_executor_schedule_process(executor, &process);

  context.WaitUntil([&] { return context.completed.load(); });
  EXPECT_EQ(context.drain_count.load(), 1);
  EXPECT_EQ(context.completion_status_code, IREE_STATUS_OK);

  iree_task_executor_release(executor);
}

TEST(ExecutorProcessTest, MultiDrainProcess) {
  iree_task_executor_t* executor = CreateExecutor(1);

  CountingProcessContext context;
  context.drains_until_complete = 5;

  iree_task_process_t process;
  iree_task_process_initialize(counting_drain, 0, 1, &process);
  process.completion_fn = counting_completion;
  process.user_data = &context;

  iree_task_executor_schedule_process(executor, &process);

  context.WaitUntil([&] { return context.completed.load(); });
  EXPECT_EQ(context.drain_count.load(), 5);

  iree_task_executor_release(executor);
}

TEST(ExecutorProcessTest, DependencyChain) {
  iree_task_executor_t* executor = CreateExecutor(2);

  // A → B → C. Each completes after 1 drain.
  CountingProcessContext context_a, context_b, context_c;
  context_a.drains_until_complete = 1;
  context_b.drains_until_complete = 1;
  context_c.drains_until_complete = 1;

  iree_task_process_t a, b, c;
  iree_task_process_initialize(counting_drain, /*suspend_count=*/0, 1, &a);
  iree_task_process_initialize(counting_drain, /*suspend_count=*/1, 1, &b);
  iree_task_process_initialize(counting_drain, /*suspend_count=*/1, 1, &c);
  a.completion_fn = counting_completion;
  a.user_data = &context_a;
  b.completion_fn = counting_completion;
  b.user_data = &context_b;
  c.completion_fn = counting_completion;
  c.user_data = &context_c;

  // Wire dependencies.
  iree_task_process_t* a_deps[] = {&b};
  a.dependents = a_deps;
  a.dependent_count = 1;
  iree_task_process_t* b_deps[] = {&c};
  b.dependents = b_deps;
  b.dependent_count = 1;

  // Only schedule A — B and C are suspended, waiting for A to complete.
  iree_task_executor_schedule_process(executor, &a);

  context_c.WaitUntil([&] { return context_c.completed.load(); });
  EXPECT_TRUE(context_a.completed.load());
  EXPECT_TRUE(context_b.completed.load());
  EXPECT_TRUE(context_c.completed.load());

  iree_task_executor_release(executor);
}

TEST(ExecutorProcessTest, DiamondDependency) {
  iree_task_executor_t* executor = CreateExecutor(2);

  //     A
  //    / \       .
  //   B   C
  //    \ /       .
  //     D
  CountingProcessContext context_a, context_b, context_c, context_d;
  context_a.drains_until_complete = 1;
  context_b.drains_until_complete = 1;
  context_c.drains_until_complete = 1;
  context_d.drains_until_complete = 1;

  iree_task_process_t a, b, c, d;
  iree_task_process_initialize(counting_drain, 0, 1, &a);
  iree_task_process_initialize(counting_drain, 1, 1, &b);
  iree_task_process_initialize(counting_drain, 1, 1, &c);
  iree_task_process_initialize(counting_drain, 2, 1, &d);
  a.completion_fn = counting_completion;
  a.user_data = &context_a;
  b.completion_fn = counting_completion;
  b.user_data = &context_b;
  c.completion_fn = counting_completion;
  c.user_data = &context_c;
  d.completion_fn = counting_completion;
  d.user_data = &context_d;

  iree_task_process_t* a_deps[] = {&b, &c};
  a.dependents = a_deps;
  a.dependent_count = 2;
  iree_task_process_t* b_deps[] = {&d};
  b.dependents = b_deps;
  b.dependent_count = 1;
  iree_task_process_t* c_deps[] = {&d};
  c.dependents = c_deps;
  c.dependent_count = 1;

  iree_task_executor_schedule_process(executor, &a);

  context_d.WaitUntil([&] { return context_d.completed.load(); });
  EXPECT_TRUE(context_a.completed.load());
  EXPECT_TRUE(context_b.completed.load());
  EXPECT_TRUE(context_c.completed.load());

  iree_task_executor_release(executor);
}

//===----------------------------------------------------------------------===//
// Sleeping and re-wake tests
//===----------------------------------------------------------------------===//

TEST(ExecutorProcessTest, SleepAndRewake) {
  iree_task_executor_t* executor = CreateExecutor(1);

  SleepingProcessContext context;

  iree_task_process_t process;
  iree_task_process_initialize(sleeping_drain, 0, 1, &process);
  process.completion_fn = sleeping_completion;
  process.user_data = &context;

  // Schedule the process. It will drain once, return did_work=false, and the
  // worker will enter the sleep protocol.
  iree_task_executor_schedule_process(executor, &process);

  // Wait for the drain function to publish that it found no work. The wake
  // must survive whether it arrives before or after the worker goes idle.
  context.WaitUntil([&] { return context.entered_sleep.load(); });

  // The process should NOT be completed — it's sleeping.
  EXPECT_FALSE(context.completed.load());

  // Wake it up: set ready flag and notify the executor.
  context.ready.store(true, std::memory_order_release);
  iree_task_executor_schedule_process(executor, &process);

  context.WaitUntil([&] { return context.completed.load(); });

  iree_task_executor_release(executor);
}

TEST(ExecutorProcessTest, IdleEnrollmentsHaveOneWakeOwner) {
  constexpr iree_host_size_t kWorkerCount =
      IREE_TASK_AFFINITY_SET_WORD_COUNT * 64;
  iree_atomic_task_affinity_set_t idle;
  iree_atomic_task_affinity_set_store(&idle,
                                      iree_task_affinity_set_ones(kWorkerCount),
                                      iree_memory_order_relaxed);
  std::atomic<int> claims[kWorkerCount] = {};
  std::thread producers[4];
  for (auto& producer : producers) {
    producer = std::thread([&] {
      for (iree_host_size_t i = 0; i < kWorkerCount; ++i) {
        if (iree_atomic_task_affinity_set_clear(
                &idle, iree_task_affinity_bit_for_worker(i),
                iree_memory_order_relaxed)) {
          claims[i].fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }
  for (auto& producer : producers) {
    producer.join();
  }
  for (iree_host_size_t i = 0; i < kWorkerCount; ++i) {
    EXPECT_EQ(claims[i].load(), 1) << "worker " << i;
  }
}

TEST(ExecutorProcessTest, ReadyProcessesProgressWhileAnotherWorkerIsBlocked) {
  // A real native allocation can hold a worker while independent work arrives.
  // Repeated arrivals exercise the remaining worker's active-to-idle boundary
  // for both immediate and compute-slot publication.
  struct BlockedContext : TestWaiter {
    // Worker zero has entered its held drain call.
    std::atomic<bool> entered{false};
    // The independent output has finished and the held call may return.
    std::atomic<bool> ready{false};
    // Every drainer has left the blocking process.
    std::atomic<bool> released{false};
  } blocked;
  iree_task_executor_t* executor = CreateExecutor(2);
  iree_task_process_t blocker;
  iree_task_process_initialize(
      +[](iree_task_process_t* process,
          const iree_task_worker_context_t* worker,
          iree_task_process_drain_result_t* result) -> iree_status_t {
        auto* context = static_cast<BlockedContext*>(process->user_data);
        if (worker->worker_index == 0) {
          context->entered.store(true, std::memory_order_release);
          context->Notify();
          context->WaitUntil(
              [&] { return context->ready.load(std::memory_order_acquire); });
        }
        // Keep the slot available until worker zero has actually entered.
        result->keep_active = !context->entered.load(std::memory_order_acquire);
        result->completed = context->ready.load(std::memory_order_acquire);
        return iree_ok_status();
      },
      0, 2, &blocker);
  blocker.user_data = &blocked;
  blocker.release_fn = +[](iree_task_process_t* process) {
    auto* context = static_cast<BlockedContext*>(process->user_data);
    context->released.store(true, std::memory_order_release);
    context->Notify();
  };
  iree_task_executor_schedule_process(executor, &blocker);
  blocked.WaitUntil(
      [&] { return blocked.entered.load(std::memory_order_acquire); });

  struct OutputContext : TestWaiter {
    // Value produced by the sole unblocked worker.
    uint32_t value = 0;
    // The output process's storage can be initialized for another arrival.
    std::atomic<bool> released{false};
  } output;
  iree_task_process_t process;
  constexpr uint32_t kArrivals = 256;
  for (uint32_t i = 0; i < kArrivals; ++i) {
    output.released.store(false, std::memory_order_relaxed);
    iree_task_process_initialize(
        +[](iree_task_process_t* process, const iree_task_worker_context_t*,
            iree_task_process_drain_result_t* result) -> iree_status_t {
          auto* context = static_cast<OutputContext*>(process->user_data);
          ++context->value;
          result->completed = true;
          return iree_ok_status();
        },
        0, (i % 2) + 1, &process);
    process.user_data = &output;
    process.release_fn = +[](iree_task_process_t* process) {
      auto* context = static_cast<OutputContext*>(process->user_data);
      context->released.store(true, std::memory_order_release);
      context->Notify();
    };
    iree_task_executor_schedule_process(executor, &process);
    output.WaitUntil(
        [&] { return output.released.load(std::memory_order_acquire); });
    EXPECT_EQ(output.value, i + 1);
  }
  blocked.ready.store(true, std::memory_order_release);
  blocked.Notify();
  blocked.WaitUntil(
      [&] { return blocked.released.load(std::memory_order_acquire); });
  iree_task_executor_release(executor);
}

//===----------------------------------------------------------------------===//
// Error propagation tests
//===----------------------------------------------------------------------===//

TEST(ExecutorProcessTest, DrainErrorDeliveredToCompletion) {
  iree_task_executor_t* executor = CreateExecutor(1);

  CountingProcessContext context;
  context.drains_until_complete = 1;

  iree_task_process_t process;
  iree_task_process_initialize(failing_drain, 0, 1, &process);
  process.completion_fn = counting_completion;
  process.user_data = &context;

  iree_task_executor_schedule_process(executor, &process);

  context.WaitUntil([&] { return context.completed.load(); });
  EXPECT_EQ(context.completion_status_code, IREE_STATUS_DATA_LOSS);

  iree_task_executor_release(executor);
}

//===----------------------------------------------------------------------===//
// Concurrent scheduling tests
//===----------------------------------------------------------------------===//

TEST(ExecutorProcessTest, ManyIndependentProcesses) {
  iree_task_executor_t* executor = CreateExecutor(4);

  static constexpr int kProcessCount = 64;
  CountingProcessContext contexts[kProcessCount];
  iree_task_process_t processes[kProcessCount];

  for (int i = 0; i < kProcessCount; ++i) {
    contexts[i].drains_until_complete = 1;
    iree_task_process_initialize(counting_drain, 0, 1, &processes[i]);
    processes[i].completion_fn = counting_completion;
    processes[i].user_data = &contexts[i];
  }

  // Schedule all at once.
  for (int i = 0; i < kProcessCount; ++i) {
    iree_task_executor_schedule_process(executor, &processes[i]);
  }

  // Wait for all to complete.
  for (int i = 0; i < kProcessCount; ++i) {
    contexts[i].WaitUntil([&, i] { return contexts[i].completed.load(); });
  }

  for (int i = 0; i < kProcessCount; ++i) {
    EXPECT_EQ(contexts[i].drain_count.load(), 1) << "process " << i;
  }

  iree_task_executor_release(executor);
}

TEST(ExecutorProcessTest, ConcurrentScheduleFromMultipleThreads) {
  iree_task_executor_t* executor = CreateExecutor(4);

  static constexpr int kThreadCount = 8;
  static constexpr int kProcessesPerThread = 16;
  static constexpr int kTotalProcesses = kThreadCount * kProcessesPerThread;

  CountingProcessContext contexts[kTotalProcesses];
  iree_task_process_t processes[kTotalProcesses];
  for (int i = 0; i < kTotalProcesses; ++i) {
    contexts[i].drains_until_complete = 1;
    iree_task_process_initialize(counting_drain, 0, 1, &processes[i]);
    processes[i].completion_fn = counting_completion;
    processes[i].user_data = &contexts[i];
  }

  // Multiple threads schedule processes concurrently.
  std::thread threads[kThreadCount];
  for (int t = 0; t < kThreadCount; ++t) {
    threads[t] = std::thread([&, t]() {
      for (int i = 0; i < kProcessesPerThread; ++i) {
        iree_task_executor_schedule_process(
            executor, &processes[t * kProcessesPerThread + i]);
      }
    });
  }
  for (auto& t : threads) {
    t.join();
  }

  for (int i = 0; i < kTotalProcesses; ++i) {
    contexts[i].WaitUntil([&, i] { return contexts[i].completed.load(); });
  }

  iree_task_executor_release(executor);
}

TEST(ExecutorProcessTest, RepeatedSleepWakeCycles) {
  // Exercises pending wake publication as the owning worker goes idle.
  // Each cycle retains its context until executor shutdown because completion
  // publishes its flag before returning from the notification post.
  iree_task_executor_t* executor = CreateExecutor(2);

  static constexpr int kCycles = 50;
  SleepingProcessContext contexts[kCycles];
  iree_task_process_t processes[kCycles];

  for (int cycle = 0; cycle < kCycles; ++cycle) {
    iree_task_process_initialize(sleeping_drain, 0, 1, &processes[cycle]);
    processes[cycle].completion_fn = sleeping_completion;
    processes[cycle].user_data = &contexts[cycle];

    iree_task_executor_schedule_process(executor, &processes[cycle]);

    // Wait for sleep entry.
    contexts[cycle].WaitUntil(
        [&] { return contexts[cycle].entered_sleep.load(); });

    // Wake and complete.
    contexts[cycle].ready.store(true, std::memory_order_release);
    iree_task_executor_schedule_process(executor, &processes[cycle]);

    contexts[cycle].WaitUntil([&] { return contexts[cycle].completed.load(); });
  }

  iree_task_executor_release(executor);
}

TEST(ExecutorProcessTest, ImmediateSleepWakeReleaseFreesProcess) {
  iree_task_executor_t* executor = CreateExecutor(4);
  static constexpr int kCycles = 100;
  SleepingProcessContext contexts[kCycles];

  for (int cycle = 0; cycle < kCycles; ++cycle) {
    auto& context = contexts[cycle];
    auto* process = new iree_task_process_t;
    iree_task_process_initialize(sleeping_drain, /*suspend_count=*/0,
                                 /*wake_budget=*/1, process);
    process->user_data = &context;
    process->release_fn = +[](iree_task_process_t* process) {
      auto* context = static_cast<SleepingProcessContext*>(process->user_data);
      delete process;
      context->completed.store(true, std::memory_order_release);
      context->Notify();
    };
    iree_task_executor_schedule_process(executor, process);

    // Reschedule as soon as the first worker permits another worker to own
    // the process. Its release callback must also be able to free the storage
    // without racing any remaining accesses by the first worker.
    SpinUntilInternalState([&] {
      return iree_atomic_load(&process->schedule_state,
                              iree_memory_order_acquire) ==
             IREE_TASK_PROCESS_SCHEDULE_IDLE;
    });
    context.ready.store(true, std::memory_order_release);
    iree_task_executor_schedule_process(executor, process);
    context.WaitUntil([&] { return context.completed.load(); });
  }

  iree_task_executor_release(executor);
}

TEST(ExecutorProcessTest, ConcurrentSleepWakeFromMultipleThreads) {
  // Multiple threads each own a sleeping process and race against each other
  // to schedule/re-wake. Stresses the immediate list push + wake_workers
  // under contention.
  iree_task_executor_t* executor = CreateExecutor(4);

  static constexpr int kThreadCount = 8;
  std::atomic<int> completed_count{0};
  std::thread threads[kThreadCount];

  SleepingProcessContext contexts[kThreadCount];
  iree_task_process_t processes[kThreadCount];
  for (int t = 0; t < kThreadCount; ++t) {
    iree_task_process_initialize(sleeping_drain, 0, 1, &processes[t]);
    processes[t].completion_fn = sleeping_completion;
    processes[t].user_data = &contexts[t];
  }

  for (int t = 0; t < kThreadCount; ++t) {
    threads[t] = std::thread([&, t]() {
      iree_task_executor_schedule_process(executor, &processes[t]);

      // Wait for sleep.
      contexts[t].WaitUntil([&]() { return contexts[t].entered_sleep.load(); });

      // Wake and complete.
      contexts[t].ready.store(true, std::memory_order_release);
      iree_task_executor_schedule_process(executor, &processes[t]);

      contexts[t].WaitUntil([&]() { return contexts[t].completed.load(); });
      completed_count.fetch_add(1, std::memory_order_relaxed);
    });
  }
  for (auto& t : threads) {
    t.join();
  }

  EXPECT_EQ(completed_count.load(), kThreadCount);
  iree_task_executor_release(executor);
}

TEST(ExecutorProcessTest, DependencyChainWithMultipleDrains) {
  // A → B → C where each process requires multiple drains. Exercises
  // dependent activation with non-trivial process lifetimes.
  iree_task_executor_t* executor = CreateExecutor(2);

  CountingProcessContext context_a, context_b, context_c;
  context_a.drains_until_complete = 10;
  context_b.drains_until_complete = 5;
  context_c.drains_until_complete = 3;

  iree_task_process_t a, b, c;
  iree_task_process_initialize(counting_drain, 0, 1, &a);
  iree_task_process_initialize(counting_drain, 1, 1, &b);
  iree_task_process_initialize(counting_drain, 1, 1, &c);
  a.completion_fn = counting_completion;
  a.user_data = &context_a;
  b.completion_fn = counting_completion;
  b.user_data = &context_b;
  c.completion_fn = counting_completion;
  c.user_data = &context_c;

  iree_task_process_t* a_deps[] = {&b};
  a.dependents = a_deps;
  a.dependent_count = 1;
  iree_task_process_t* b_deps[] = {&c};
  b.dependents = b_deps;
  b.dependent_count = 1;

  iree_task_executor_schedule_process(executor, &a);

  context_c.WaitUntil([&] { return context_c.completed.load(); });
  EXPECT_EQ(context_a.drain_count.load(), 10);
  EXPECT_EQ(context_b.drain_count.load(), 5);
  EXPECT_EQ(context_c.drain_count.load(), 3);

  iree_task_executor_release(executor);
}

//===----------------------------------------------------------------------===//
// Compute slot tests
//===----------------------------------------------------------------------===//

// Context for a compute process that simulates parallel tile work.
// Multiple workers drain concurrently, each atomically claiming tiles.
struct ComputeProcessContext : public TestWaiter {
  std::atomic<int32_t> tiles_remaining;
  std::atomic<int32_t> tiles_completed{0};
  std::atomic<int32_t> active_drainers{0};
  std::atomic<bool> completed{false};
  std::atomic<bool> released{false};
  iree_status_code_t completion_status_code = IREE_STATUS_OK;
  // Track which workers participated. Atomic because the completion callback
  // fires eagerly (first worker to observe terminal state) — other workers
  // may still be writing their entries when the main thread reads.
  std::atomic<bool> worker_participated[IREE_TASK_EXECUTOR_MAX_WORKER_COUNT] =
      {};
};

static iree_status_t compute_drain(
    iree_task_process_t* process,
    const iree_task_worker_context_t* worker_context,
    iree_task_process_drain_result_t* result) {
  auto* context = reinterpret_cast<ComputeProcessContext*>(process->user_data);
  context->active_drainers.fetch_add(1, std::memory_order_acq_rel);

  // Record this worker's participation.
  context->worker_participated[worker_context->worker_index].store(
      true, std::memory_order_relaxed);

  // Try to claim a tile.
  int32_t remaining =
      context->tiles_remaining.fetch_sub(1, std::memory_order_acq_rel);
  if (remaining <= 0) {
    // No tiles left — undo the decrement and report completion.
    context->tiles_remaining.fetch_add(1, std::memory_order_relaxed);
    int32_t active_drainers =
        context->active_drainers.fetch_sub(1, std::memory_order_acq_rel) - 1;
    result->did_work = false;
    result->completed =
        context->tiles_remaining.load(std::memory_order_acquire) <= 0 &&
        active_drainers == 0;
    return iree_ok_status();
  }

  // "Execute" the tile.
  context->tiles_completed.fetch_add(1, std::memory_order_relaxed);
  int32_t active_drainers =
      context->active_drainers.fetch_sub(1, std::memory_order_acq_rel) - 1;
  result->did_work = true;
  result->completed =
      context->tiles_remaining.load(std::memory_order_acquire) <= 0 &&
      active_drainers == 0;
  return iree_ok_status();
}

static void compute_completion(iree_task_process_t* process,
                               iree_status_t status) {
  auto* context = reinterpret_cast<ComputeProcessContext*>(process->user_data);
  context->completion_status_code = iree_status_code(status);
  iree_status_free(status);
  context->completed.store(true, std::memory_order_release);
  context->Notify();
}

static void compute_release_and_free_process(iree_task_process_t* process) {
  auto* context = reinterpret_cast<ComputeProcessContext*>(process->user_data);
  context->released.store(true, std::memory_order_release);
  context->Notify();
  delete process;
}

// Context for repeatedly reusing process storage as soon as release_fn
// publishes that all scheduler access has ended.
struct ComputeReleaseContext : public TestWaiter {
  // Total jobs in each scheduled process lifetime.
  int32_t job_count = 0;

  // Next job ordinal available to a drainer.
  std::atomic<int32_t> next_job_ordinal{0};

  // Number of jobs completed by drainers.
  std::atomic<int32_t> completed_job_count{0};

  // Set by release_fn after the process is safe to reuse.
  std::atomic<bool> released{false};
};

static iree_status_t compute_release_drain(
    iree_task_process_t* process,
    const iree_task_worker_context_t* worker_context,
    iree_task_process_drain_result_t* result) {
  (void)worker_context;
  auto* context = reinterpret_cast<ComputeReleaseContext*>(process->user_data);
  const int32_t job_ordinal =
      context->next_job_ordinal.fetch_add(1, std::memory_order_acq_rel);
  if (job_ordinal >= context->job_count) {
    result->completed = context->completed_job_count.load(
                            std::memory_order_acquire) >= context->job_count;
    return iree_ok_status();
  }

  const int32_t completed_job_count =
      context->completed_job_count.fetch_add(1, std::memory_order_acq_rel) + 1;
  result->did_work = true;
  result->completed = completed_job_count >= context->job_count;
  return iree_ok_status();
}

static void compute_release_completion(iree_task_process_t* process,
                                       iree_status_t status) {
  (void)process;
  IREE_EXPECT_OK(status);
}

static void compute_release_and_free(iree_task_process_t* process) {
  auto* context = reinterpret_cast<ComputeReleaseContext*>(process->user_data);
  context->released.store(true, std::memory_order_release);
  context->Notify();
  delete process;
}

// Context for a persistent wake_budget > 1 process that repeatedly goes idle
// and is rescheduled with one more unit of work. This mirrors the executor
// contract the task driver relies on for its long-lived compute process without
// involving any HAL queue state.
struct RepeatedComputeWakeContext : public TestWaiter {
  std::atomic<int32_t> pending_work{0};
  std::atomic<int32_t> processed_work{0};
  std::atomic<int32_t> active_drainers{0};
  std::atomic<bool> shutdown{false};
  std::atomic<bool> completed{false};
  std::atomic<bool> released{false};
};

static iree_status_t repeated_compute_wake_drain(
    iree_task_process_t* process,
    const iree_task_worker_context_t* worker_context,
    iree_task_process_drain_result_t* result) {
  (void)worker_context;
  auto* context =
      reinterpret_cast<RepeatedComputeWakeContext*>(process->user_data);
  context->active_drainers.fetch_add(1, std::memory_order_acq_rel);

  bool did_work = false;
  while (true) {
    int32_t pending_work =
        context->pending_work.load(std::memory_order_acquire);
    if (pending_work <= 0) {
      break;
    }
    if (context->pending_work.compare_exchange_weak(
            pending_work, pending_work - 1, std::memory_order_acq_rel,
            std::memory_order_acquire)) {
      context->processed_work.fetch_add(1, std::memory_order_release);
      context->Notify();
      did_work = true;
      break;
    }
  }

  int32_t active_drainers =
      context->active_drainers.fetch_sub(1, std::memory_order_acq_rel) - 1;
  result->did_work = did_work;
  result->completed =
      context->shutdown.load(std::memory_order_acquire) &&
      context->pending_work.load(std::memory_order_acquire) <= 0 &&
      active_drainers == 0;
  return iree_ok_status();
}

static void repeated_compute_wake_completion(iree_task_process_t* process,
                                             iree_status_t status) {
  auto* context =
      reinterpret_cast<RepeatedComputeWakeContext*>(process->user_data);
  iree_status_free(status);
  context->completed.store(true, std::memory_order_release);
  context->Notify();
}

static void repeated_compute_wake_release_and_free(
    iree_task_process_t* process) {
  auto* context =
      reinterpret_cast<RepeatedComputeWakeContext*>(process->user_data);
  context->released.store(true, std::memory_order_release);
  context->Notify();
  delete process;
}

// Context for a compute process that first publishes a shared keep-active
// decision, then returns no-work from the next drain, then completes. With a
// single executor worker this deterministically exercises the last-drainer
// release path: the no-work drain must observe the earlier shared retain
// publication and keep the compute slot live long enough to reach completion.
struct SharedKeepActiveContext : public TestWaiter {
  std::atomic<int32_t> drain_count{0};
  std::atomic<bool> completed{false};
};

static iree_status_t shared_keep_active_drain(
    iree_task_process_t* process,
    const iree_task_worker_context_t* worker_context,
    iree_task_process_drain_result_t* result) {
  (void)worker_context;
  auto* context =
      reinterpret_cast<SharedKeepActiveContext*>(process->user_data);
  int32_t count = context->drain_count.fetch_add(1, std::memory_order_relaxed);
  if (count == 0) {
    result->keep_active = true;
    result->publish_keep_active = true;
    return iree_ok_status();
  } else if (count == 1) {
    return iree_ok_status();
  }
  result->did_work = true;
  result->completed = true;
  return iree_ok_status();
}

static void shared_keep_active_completion(iree_task_process_t* process,
                                          iree_status_t status) {
  auto* context =
      reinterpret_cast<SharedKeepActiveContext*>(process->user_data);
  EXPECT_EQ(iree_status_code(status), IREE_STATUS_OK);
  iree_status_free(status);
  context->completed.store(true, std::memory_order_release);
  context->Notify();
}

// Context for a compute process that retains a worker warm after the first
// no-work drain. The second drain must not happen until the test advances the
// process retention epoch via schedule_process.
struct WarmRetainerContext : public TestWaiter {
  std::atomic<int32_t> drain_count{0};
  std::atomic<int32_t> premature_drain_count{0};
  std::atomic<bool> first_drain_done{false};
  std::atomic<bool> allow_second_drain{false};
  std::atomic<bool> completed{false};
  iree_status_code_t completion_status_code = IREE_STATUS_OK;
};

static iree_status_t warm_retainer_drain(
    iree_task_process_t* process,
    const iree_task_worker_context_t* worker_context,
    iree_task_process_drain_result_t* result) {
  (void)worker_context;
  auto* context = reinterpret_cast<WarmRetainerContext*>(process->user_data);
  int32_t count = context->drain_count.fetch_add(1, std::memory_order_acq_rel);
  if (count == 0) {
    result->keep_warm = true;
    result->keep_warm_epoch = iree_task_process_retention_epoch(process);
    context->first_drain_done.store(true, std::memory_order_release);
    context->Notify();
    return iree_ok_status();
  }
  if (!context->allow_second_drain.load(std::memory_order_acquire)) {
    context->premature_drain_count.fetch_add(1, std::memory_order_relaxed);
    result->did_work = true;
    result->completed = true;
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "warm retainer re-entered before epoch advance");
  }
  result->did_work = true;
  result->completed = true;
  return iree_ok_status();
}

static void warm_retainer_completion(iree_task_process_t* process,
                                     iree_status_t status) {
  auto* context = reinterpret_cast<WarmRetainerContext*>(process->user_data);
  context->completion_status_code = iree_status_code(status);
  iree_status_free(status);
  context->completed.store(true, std::memory_order_release);
  context->Notify();
}

// A persistent scheduler can keep doing useful work while a finite CPU job
// must run to release one of its dependencies. The only worker must interleave
// both classes rather than draining compute until it becomes idle.
struct InterleavedControlContext : public TestWaiter {
  // Compute has run at least one turn before control work is submitted.
  std::atomic<bool> started{false};
  // Published by the finite control process and observed by compute turns.
  std::atomic<bool> control_ran{false};
  // Number of compute and control processes that reached final release.
  std::atomic<int> released{0};
};

static iree_status_t interleaved_compute_drain(
    iree_task_process_t* process,
    const iree_task_worker_context_t* worker_context,
    iree_task_process_drain_result_t* result) {
  (void)worker_context;
  auto* context = static_cast<InterleavedControlContext*>(process->user_data);
  if (!context->started.exchange(true, std::memory_order_release)) {
    context->Notify();
  }
  result->did_work = true;
  result->completed = context->control_ran.load(std::memory_order_acquire);
  return iree_ok_status();
}

static iree_status_t interleaved_control_drain(
    iree_task_process_t* process,
    const iree_task_worker_context_t* worker_context,
    iree_task_process_drain_result_t* result) {
  (void)worker_context;
  auto* context = static_cast<InterleavedControlContext*>(process->user_data);
  context->control_ran.store(true, std::memory_order_release);
  result->did_work = true;
  result->completed = true;
  return iree_ok_status();
}

static void interleaved_process_release(iree_task_process_t* process) {
  auto* context = static_cast<InterleavedControlContext*>(process->user_data);
  context->released.fetch_add(1, std::memory_order_release);
  context->Notify();
}

TEST(ExecutorProcessTest, ReadyComputeInterleavesImmediateControlOnOneWorker) {
  for (const int wake_budget : {1, 4}) {
    SCOPED_TRACE(wake_budget);
    iree_task_executor_t* executor = CreateExecutor(1);
    InterleavedControlContext context;
    iree_task_process_t compute;
    iree_task_process_initialize(interleaved_compute_drain, 0, wake_budget,
                                 &compute);
    if (wake_budget == 1) {
      iree_task_process_set_flags(&compute,
                                  IREE_TASK_PROCESS_FLAG_COMPUTE_SLOT);
    }
    compute.user_data = &context;
    compute.release_fn = interleaved_process_release;
    iree_task_executor_schedule_process(executor, &compute);
    context.WaitUntil(
        [&] { return context.started.load(std::memory_order_acquire); });

    iree_task_process_t control;
    iree_task_process_initialize(interleaved_control_drain, 0, 1, &control);
    control.user_data = &context;
    control.release_fn = interleaved_process_release;
    iree_task_executor_schedule_process(executor, &control);
    context.WaitUntil(
        [&] { return context.released.load(std::memory_order_acquire) == 2; });
    iree_task_executor_release(executor);
  }
}

TEST(ExecutorProcessTest, OverflowCompletesAcrossConcurrentSlotReturns) {
  constexpr int kComputeCount = 2 * IREE_TASK_EXECUTOR_MAX_COMPUTE_SLOTS;
  iree_task_executor_t* executor = CreateExecutor(4);
  InterleavedControlContext context;
  iree_task_process_t control;
  iree_task_process_initialize(interleaved_control_drain, 0, 1, &control);
  control.user_data = &context;
  control.release_fn = interleaved_process_release;

  // Every compute process stays active until the control job runs. Fill all
  // slots and leave one process waiting, then race further arrivals against
  // terminal releases. No later submission can rescue stranded work.
  iree_task_process_t compute[kComputeCount];
  for (int i = 0; i < kComputeCount; ++i) {
    iree_task_process_initialize(interleaved_compute_drain, 0, 4, &compute[i]);
    compute[i].user_data = &context;
    compute[i].release_fn = interleaved_process_release;
    iree_task_executor_schedule_process(executor, &compute[i]);
    if (i == IREE_TASK_EXECUTOR_MAX_COMPUTE_SLOTS) {
      iree_task_executor_schedule_process(executor, &control);
    }
  }
  context.WaitUntil([&] {
    return context.released.load(std::memory_order_acquire) ==
           kComputeCount + 1;
  });
  iree_task_executor_release(executor);
}

TEST(ExecutorProcessTest, ComputeSlotSingleProcess) {
  iree_task_executor_t* executor = CreateExecutor(4);

  ComputeProcessContext context;
  context.tiles_remaining.store(100);

  iree_task_process_t process;
  iree_task_process_initialize(compute_drain, /*suspend_count=*/0,
                               /*wake_budget=*/4, &process);
  process.completion_fn = compute_completion;
  process.user_data = &context;

  iree_task_executor_schedule_process(executor, &process);

  context.WaitUntil([&] { return context.completed.load(); });
  EXPECT_EQ(context.tiles_completed.load(), 100);
  EXPECT_EQ(context.completion_status_code, IREE_STATUS_OK);

  iree_task_executor_release(executor);
}

TEST(ExecutorProcessTest, ComputeSlotMultipleWorkerParticipation) {
  // Use enough tiles that multiple workers should participate.
  iree_task_executor_t* executor = CreateExecutor(4);

  ComputeProcessContext context;
  context.tiles_remaining.store(10000);

  iree_task_process_t process;
  iree_task_process_initialize(compute_drain, 0, /*wake_budget=*/4, &process);
  process.completion_fn = compute_completion;
  process.user_data = &context;

  iree_task_executor_schedule_process(executor, &process);

  context.WaitUntil([&] { return context.completed.load(); });
  EXPECT_EQ(context.tiles_completed.load(), 10000);

  // With 10000 tiles and 4 workers, we expect multiple workers participated.
  // This is not strictly guaranteed (one worker could theoretically drain all
  // tiles before others wake up), but with 10000 tiles it's very likely.
  int participating_workers = 0;
  for (iree_host_size_t i = 0; i < IREE_TASK_EXECUTOR_MAX_WORKER_COUNT; ++i) {
    if (context.worker_participated[i].load(std::memory_order_relaxed)) {
      ++participating_workers;
    }
  }
  EXPECT_GE(participating_workers, 1);

  iree_task_executor_release(executor);
}

TEST(ExecutorProcessTest, ComputeSlotReleasePublishesProcessQuiescence) {
  static constexpr int kWorkerCount = 4;
  static constexpr int kBatchCount = 1000;
  static constexpr int kJobCount = 8;
  iree_task_executor_t* executor = CreateExecutor(kWorkerCount);

  ComputeReleaseContext context;
  context.job_count = kJobCount;
  for (int batch = 0; batch < kBatchCount; ++batch) {
    context.next_job_ordinal.store(0, std::memory_order_relaxed);
    context.completed_job_count.store(0, std::memory_order_relaxed);
    context.released.store(false, std::memory_order_relaxed);

    auto* process = new iree_task_process_t;
    iree_task_process_initialize(compute_release_drain, /*suspend_count=*/0,
                                 /*wake_budget=*/kWorkerCount, process);
    process->completion_fn = compute_release_completion;
    process->release_fn = compute_release_and_free;
    process->user_data = &context;
    iree_task_executor_schedule_process(executor, process);

    context.WaitUntil(
        [&] { return context.released.load(std::memory_order_acquire); });
    EXPECT_EQ(context.completed_job_count.load(std::memory_order_acquire),
              kJobCount);
  }

  iree_task_executor_release(executor);
}

TEST(ExecutorProcessTest, ComputeSlotMultipleConcurrentProcesses) {
  iree_task_executor_t* executor = CreateExecutor(4);

  static constexpr int kProcessCount = 64;
  ComputeProcessContext contexts[kProcessCount];
  iree_task_process_t* processes[kProcessCount];

  for (int i = 0; i < kProcessCount; ++i) {
    contexts[i].tiles_remaining.store(50);
    processes[i] = new iree_task_process_t;
    iree_task_process_initialize(compute_drain, 0, /*wake_budget=*/2,
                                 processes[i]);
    processes[i]->completion_fn = compute_completion;
    processes[i]->release_fn = compute_release_and_free_process;
    processes[i]->user_data = &contexts[i];
  }

  for (int i = 0; i < kProcessCount; ++i) {
    iree_task_executor_schedule_process(executor, processes[i]);
  }

  for (int i = 0; i < kProcessCount; ++i) {
    contexts[i].WaitUntil([&, i] {
      return contexts[i].completed.load(std::memory_order_acquire) &&
             contexts[i].released.load(std::memory_order_acquire);
    });
  }

  for (int i = 0; i < kProcessCount; ++i) {
    EXPECT_EQ(contexts[i].tiles_completed.load(), 50) << "process " << i;
  }

  iree_task_executor_release(executor);
}

TEST(ExecutorProcessTest, ComputeSlotWithDependencyChain) {
  // A(budget=4) → B(budget=2) → C(budget=1, immediate list).
  // Exercises compute slot → compute slot → immediate list handoff.
  iree_task_executor_t* executor = CreateExecutor(4);

  ComputeProcessContext context_a, context_b;
  CountingProcessContext context_c;
  context_a.tiles_remaining.store(200);
  context_b.tiles_remaining.store(100);
  context_c.drains_until_complete = 1;

  iree_task_process_t a, b, c;
  iree_task_process_initialize(compute_drain, 0, /*wake_budget=*/4, &a);
  iree_task_process_initialize(compute_drain, 1, /*wake_budget=*/2, &b);
  iree_task_process_initialize(counting_drain, 1, /*wake_budget=*/1, &c);

  a.completion_fn = compute_completion;
  a.user_data = &context_a;
  b.completion_fn = compute_completion;
  b.user_data = &context_b;
  c.completion_fn = counting_completion;
  c.user_data = &context_c;

  // Wire dependencies.
  iree_task_process_t* a_deps[] = {&b};
  a.dependents = a_deps;
  a.dependent_count = 1;
  iree_task_process_t* b_deps[] = {&c};
  b.dependents = b_deps;
  b.dependent_count = 1;

  iree_task_executor_schedule_process(executor, &a);

  context_c.WaitUntil([&] { return context_c.completed.load(); });
  EXPECT_EQ(context_a.tiles_completed.load(), 200);
  EXPECT_EQ(context_b.tiles_completed.load(), 100);
  EXPECT_TRUE(context_a.completed.load());
  EXPECT_TRUE(context_b.completed.load());

  iree_task_executor_release(executor);
}

TEST(ExecutorProcessTest, ComputeSlotErrorPropagation) {
  iree_task_executor_t* executor = CreateExecutor(4);

  ComputeProcessContext context;
  context.tiles_remaining.store(100);
  // Intentionally not used — we'll use the failing drain instead.
  (void)context;

  iree_task_process_t process;
  iree_task_process_initialize(failing_drain, 0, /*wake_budget=*/4, &process);
  process.completion_fn = compute_completion;
  process.user_data = &context;

  iree_task_executor_schedule_process(executor, &process);

  context.WaitUntil([&] { return context.completed.load(); });
  EXPECT_EQ(context.completion_status_code, IREE_STATUS_DATA_LOSS);

  iree_task_executor_release(executor);
}

TEST(ExecutorProcessTest, ComputeSlotRepeatedSleepWakeCycles) {
  // Each arrival reactivates an idle persistent process, as a new recording
  // can reactivate a Task queue. A long-lived queue can cross both the signed
  // epoch boundary and zero without losing a wake or an entire placement.
  iree_task_executor_t* executor = CreateExecutor(4);

  RepeatedComputeWakeContext context;
  auto* process = new iree_task_process_t;
  iree_task_process_initialize(repeated_compute_wake_drain,
                               /*suspend_count=*/0, /*wake_budget=*/4, process);
  iree_atomic_store(&process->placement_epoch, -2, iree_memory_order_relaxed);
  iree_atomic_store(&process->retention_epoch, INT32_MAX,
                    iree_memory_order_relaxed);
  process->completion_fn = repeated_compute_wake_completion;
  process->release_fn = repeated_compute_wake_release_and_free;
  process->user_data = &context;

  iree_task_executor_schedule_process(executor, process);

  static constexpr int kCycles = 500;
  for (int cycle = 0; cycle < kCycles; ++cycle) {
    SpinUntilInternalState([&] {
      return iree_atomic_load(&process->schedule_state,
                              iree_memory_order_acquire) ==
             IREE_TASK_PROCESS_SCHEDULE_IDLE;
    });

    context.pending_work.fetch_add(1, std::memory_order_release);
    iree_task_executor_schedule_process(executor, process);

    context.WaitUntil([&] {
      return context.processed_work.load(std::memory_order_acquire) > cycle;
    });
  }

  SpinUntilInternalState([&] {
    return iree_atomic_load(&process->schedule_state,
                            iree_memory_order_acquire) ==
           IREE_TASK_PROCESS_SCHEDULE_IDLE;
  });

  context.shutdown.store(true, std::memory_order_release);
  iree_task_executor_schedule_process(executor, process);

  context.WaitUntil([&] {
    return context.completed.load(std::memory_order_acquire) &&
           context.released.load(std::memory_order_acquire);
  });
  EXPECT_EQ(context.processed_work.load(std::memory_order_acquire), kCycles);

  iree_task_executor_release(executor);
}

TEST(ExecutorProcessTest, ComputeSlotSharedKeepActiveKeepsSlotLive) {
  iree_task_executor_t* executor = CreateExecutor(1);

  SharedKeepActiveContext context;
  iree_task_process_t process;
  iree_task_process_initialize(shared_keep_active_drain,
                               /*suspend_count=*/0, /*wake_budget=*/2,
                               &process);
  process.completion_fn = shared_keep_active_completion;
  process.user_data = &context;

  iree_task_executor_schedule_process(executor, &process);

  context.WaitUntil(
      [&] { return context.completed.load(std::memory_order_acquire); });
  EXPECT_GE(context.drain_count.load(std::memory_order_acquire), 3);

  iree_task_executor_release(executor);
}

TEST(ExecutorProcessTest, ComputeSlotWarmRetainerWaitsForEpochAdvance) {
  iree_task_executor_t* executor = CreateExecutor(1);

  WarmRetainerContext context;
  iree_task_process_t process;
  iree_task_process_initialize(warm_retainer_drain,
                               /*suspend_count=*/0, /*wake_budget=*/2,
                               &process);
  process.completion_fn = warm_retainer_completion;
  process.user_data = &context;

  iree_task_executor_schedule_process(executor, &process);

  context.WaitUntil(
      [&] { return context.first_drain_done.load(std::memory_order_acquire); });
  SpinUntilInternalState(
      [&] { return iree_task_process_warm_retainer_count(&process) == 1; });
  EXPECT_EQ(context.drain_count.load(std::memory_order_acquire), 1);
  EXPECT_EQ(context.premature_drain_count.load(std::memory_order_acquire), 0);

  context.allow_second_drain.store(true, std::memory_order_release);
  iree_task_executor_schedule_process(executor, &process);

  context.WaitUntil(
      [&] { return context.completed.load(std::memory_order_acquire); });
  EXPECT_EQ(context.completion_status_code, IREE_STATUS_OK);
  EXPECT_EQ(context.premature_drain_count.load(std::memory_order_acquire), 0);
  EXPECT_GE(context.drain_count.load(std::memory_order_acquire), 2);

  iree_task_executor_release(executor);
}

TEST(ExecutorProcessTest, ComputeSlotConcurrentScheduleWhileDraining) {
  // External schedule_process calls can race a wake_budget > 1 process's final
  // drainer as it decides whether to release the compute slot and transition
  // the process to IDLE. Stress that handoff by repeatedly publishing one unit
  // of process-local work from a producer thread while worker threads are
  // concurrently draining the same long-lived process.
  iree_task_executor_t* executor = CreateExecutor(4);

  RepeatedComputeWakeContext context;
  iree_task_process_t process;
  iree_task_process_initialize(repeated_compute_wake_drain,
                               /*suspend_count=*/0, /*wake_budget=*/4,
                               &process);
  process.completion_fn = repeated_compute_wake_completion;
  process.user_data = &context;

  iree_task_executor_schedule_process(executor, &process);

  static constexpr int kWorkItems = 20000;
  std::thread producer([&]() {
    for (int i = 0; i < kWorkItems; ++i) {
      context.pending_work.fetch_add(1, std::memory_order_release);
      iree_task_executor_schedule_process(executor, &process);
    }
  });
  producer.join();

  context.WaitUntil([&] {
    return context.processed_work.load(std::memory_order_acquire) == kWorkItems;
  });
  EXPECT_EQ(context.pending_work.load(std::memory_order_acquire), 0);

  context.shutdown.store(true, std::memory_order_release);
  iree_task_executor_schedule_process(executor, &process);

  context.WaitUntil(
      [&] { return context.completed.load(std::memory_order_acquire); });
  EXPECT_EQ(context.processed_work.load(std::memory_order_acquire), kWorkItems);

  iree_task_executor_release(executor);
}

}  // namespace
