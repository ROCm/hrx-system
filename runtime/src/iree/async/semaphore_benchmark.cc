// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <numeric>
#include <thread>
#include <vector>

#include "benchmark/benchmark.h"
#include "iree/async/proactor_platform.h"
#include "iree/async/semaphore.h"
#include "iree/base/api.h"

namespace {

struct Timelines {
  explicit Timelines(size_t count) : semaphores(count) {
    IREE_CHECK_OK(iree_async_proactor_create_platform(
        iree_async_proactor_options_default(), iree_allocator_system(),
        &proactor));
    for (auto& semaphore : semaphores) {
      IREE_CHECK_OK(iree_async_semaphore_create(
          proactor, 0, 0, iree_allocator_system(), &semaphore));
    }
  }
  Timelines(const Timelines&) = delete;
  Timelines& operator=(const Timelines&) = delete;
  ~Timelines() {
    for (auto* semaphore : semaphores) {
      iree_async_semaphore_release(semaphore);
    }
    iree_async_proactor_release(proactor);
  }

  // Shared by the software timelines for the duration of the benchmark.
  iree_async_proactor_t* proactor = nullptr;
  // Independent timelines initialized to zero.
  std::vector<iree_async_semaphore_t*> semaphores;
};

// Registration order is independent of the order of timeline advancement.
enum class Order { kForward, kReverse, kInterleaved };
// Isolates acceptance, active cancellation, and completion plus tracker
// cleanup.
enum class Operation {
  kRegister,
  kCancel,
  kSignalAndCancel,
  kSignalBelowMinimum
};

// Uses the real software timeline and public timepoint APIs. Capacity is warmed
// before measurement; final draining and all unrelated setup are untimed. Each
// iteration measures at least 256 operations across independent wait sets,
// reported through items_per_second.
template <Operation operation, Order order>
void BM_Timepoints(benchmark::State& state) {
  const size_t count = static_cast<size_t>(state.range(0));
  // Batch small wait sets to amortize clock/pause overhead without charging
  // setup to the operation under test.
  const size_t batch_count = count < 256 ? 256 / count : 1;
  Timelines timelines(batch_count);
  auto& semaphores = timelines.semaphores;
  std::vector<iree_async_semaphore_timepoint_t> points(batch_count * count);
  std::vector<size_t> indices(count);
  std::iota(indices.begin(), indices.end(), size_t{0});
  for (size_t i = 0; i < count; ++i) {
    if constexpr (order == Order::kReverse) {
      indices[i] = count - i - 1;
    }
    if constexpr (order == Order::kInterleaved) {
      indices[i] = i * 73 % count;
    }
  }
  for (auto& point : points) {
    point.callback = [](void*, iree_async_semaphore_timepoint_t*,
                        iree_status_t status) { IREE_CHECK_OK(status); };
  }
  uint64_t base = 0;
  const size_t pending_offset =
      operation == Operation::kSignalBelowMinimum ? count : 0;
  auto register_points = [&] {
    for (size_t batch = 0; batch < batch_count; ++batch) {
      for (size_t index : indices) {
        IREE_CHECK_OK(iree_async_semaphore_acquire_timepoint(
            semaphores[batch], base + pending_offset + index + 1,
            &points[batch * count + index]));
      }
    }
  };
  auto drain = [&] {
    for (auto* semaphore : semaphores) {
      IREE_CHECK_OK(iree_async_semaphore_signal(
          semaphore, base + pending_offset + count, nullptr));
    }
  };
  register_points();
  drain();
  base += pending_offset + count;

  for (auto _ : state) {
    if constexpr (operation != Operation::kRegister) {
      state.PauseTiming();
      register_points();
      state.ResumeTiming();
    }
    if constexpr (operation == Operation::kRegister) {
      register_points();
    } else if constexpr (operation == Operation::kCancel) {
      for (auto& point : points) {
        benchmark::DoNotOptimize(
            iree_async_semaphore_cancel_timepoint(point.semaphore, &point));
      }
    } else {
      for (size_t batch = 0; batch < batch_count; ++batch) {
        for (size_t i = 0; i < count; ++i) {
          IREE_CHECK_OK(iree_async_semaphore_signal(semaphores[batch],
                                                    base + i + 1, nullptr));
          if constexpr (operation == Operation::kSignalAndCancel) {
            // Mirrors tracker finalization of an already-dispatched point
            // while later epochs remain pending on this same semaphore.
            benchmark::DoNotOptimize(iree_async_semaphore_cancel_timepoint(
                semaphores[batch], &points[batch * count + i]));
          }
        }
      }
    }
    state.PauseTiming();
    if constexpr (operation != Operation::kSignalAndCancel) {
      drain();
    }
    base += pending_offset + count;
    state.ResumeTiming();
  }
  state.SetItemsProcessed(state.iterations() *
                          static_cast<int64_t>(batch_count * count));
}

BENCHMARK_TEMPLATE(BM_Timepoints, Operation::kRegister, Order::kForward)
    ->Arg(1)
    ->Arg(8)
    ->Arg(128)
    ->Arg(2048)
    ->Iterations(200);
BENCHMARK_TEMPLATE(BM_Timepoints, Operation::kRegister, Order::kReverse)
    ->Arg(1)
    ->Arg(8)
    ->Arg(128)
    ->Arg(2048)
    ->Iterations(200);
BENCHMARK_TEMPLATE(BM_Timepoints, Operation::kRegister, Order::kInterleaved)
    ->Arg(1)
    ->Arg(8)
    ->Arg(128)
    ->Arg(2048)
    ->Iterations(200);
BENCHMARK_TEMPLATE(BM_Timepoints, Operation::kCancel, Order::kInterleaved)
    ->Arg(1)
    ->Arg(8)
    ->Arg(128)
    ->Arg(2048)
    ->Iterations(200);
BENCHMARK_TEMPLATE(BM_Timepoints, Operation::kSignalAndCancel,
                   Order::kInterleaved)
    ->Arg(1)
    ->Arg(8)
    ->Arg(128)
    ->Arg(2048)
    ->Iterations(200);

BENCHMARK_TEMPLATE(BM_Timepoints, Operation::kSignalBelowMinimum,
                   Order::kInterleaved)
    ->Arg(1)
    ->Arg(8)
    ->Arg(128)
    ->Arg(2048)
    ->Iterations(200);

// One satisfied wait per iteration. ALL has every input ready. For ANY, only
// the last input is ready and the others remain pending across iterations.
void BM_MultiWaitReady(benchmark::State& state, iree_async_wait_mode_t mode) {
  const size_t count = static_cast<size_t>(state.range(0));
  Timelines timelines(count);
  std::vector<uint64_t> values(count, mode == IREE_ASYNC_WAIT_MODE_ANY ? 1 : 0);
  values.back() = 0;
  for (auto _ : state) {
    IREE_CHECK_OK(iree_async_semaphore_multi_wait(
        mode, timelines.semaphores.data(), values.data(), count,
        iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE,
        iree_allocator_system()));
  }
}
BENCHMARK_CAPTURE(BM_MultiWaitReady, All, IREE_ASYNC_WAIT_MODE_ALL)
    ->Arg(1)
    ->Arg(2)
    ->Arg(8)
    ->Arg(32);
BENCHMARK_CAPTURE(BM_MultiWaitReady, Any, IREE_ASYNC_WAIT_MODE_ANY)
    ->Arg(2)
    ->Arg(8)
    ->Arg(32);

// One round trip per iteration. Two threads exchange a request and wait for
// all its replies using the same policy in both directions. Neither can run
// ahead of the other. The first round warms both threads before timing starts.
void BM_MultiWaitRoundTrip(benchmark::State& state,
                           iree_async_wait_flags_t flags) {
  const size_t count = static_cast<size_t>(state.range(0));
  Timelines timelines(1 + count);
  auto* request = timelines.semaphores.front();
  auto** replies = timelines.semaphores.data() + 1;
  const uint64_t rounds = 1 + static_cast<uint64_t>(state.max_iterations);
  std::vector<uint64_t> values(count);
  std::thread responder([&] {
    for (uint64_t value = 1; value <= rounds; ++value) {
      IREE_CHECK_OK(iree_async_semaphore_multi_wait(
          IREE_ASYNC_WAIT_MODE_ALL, &request, &value, 1,
          iree_infinite_timeout(), flags, iree_allocator_system()));
      for (size_t i = 0; i < count; ++i) {
        IREE_CHECK_OK(iree_async_semaphore_signal(replies[i], value, nullptr));
      }
    }
  });
  auto round_trip = [&] {
    for (auto& value : values) {
      ++value;
    }
    IREE_CHECK_OK(iree_async_semaphore_signal(request, values[0], nullptr));
    IREE_CHECK_OK(iree_async_semaphore_multi_wait(
        IREE_ASYNC_WAIT_MODE_ALL, replies, values.data(), count,
        iree_infinite_timeout(), flags, iree_allocator_system()));
  };
  round_trip();
  for (auto _ : state) {
    round_trip();
  }
  responder.join();
}
BENCHMARK_CAPTURE(BM_MultiWaitRoundTrip, Blocking, IREE_ASYNC_WAIT_FLAG_NONE)
    ->Arg(1)
    ->Arg(8)
    ->MeasureProcessCPUTime()
    ->UseRealTime();
BENCHMARK_CAPTURE(BM_MultiWaitRoundTrip, Active, IREE_ASYNC_WAIT_FLAG_ACTIVE)
    ->Arg(1)
    ->Arg(8)
    ->MeasureProcessCPUTime()
    ->UseRealTime();

}  // namespace
