// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "common/stream.h"

#include <array>
#include <barrier>
#include <thread>
#include <utility>

#include "common/context.h"
#include "common/device.h"
#include "common/hrx_bridge.h"
#include "common/module.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "libhrx/src/libhrx/device.h"

namespace {

template <typename Cleanup>
class ScopeExit {
 public:
  explicit ScopeExit(Cleanup cleanup) : cleanup_(std::move(cleanup)) {}
  ~ScopeExit() { cleanup_(); }
  ScopeExit(const ScopeExit&) = delete;
  ScopeExit& operator=(const ScopeExit&) = delete;

 private:
  // Called once when this object leaves scope.
  Cleanup cleanup_;
};
template <typename Cleanup>
ScopeExit(Cleanup) -> ScopeExit<Cleanup>;

class StreamTest : public ::testing::Test {
 protected:
  // Owns the task device and its runtime through fixture cleanup.
  hrx_device_group_t group_ = nullptr;

  void SetUp() override {
    hrx_runtime_t runtime = nullptr;
    IREE_ASSERT_OK(HRX_CALL(
        hrx_runtime_create(nullptr, hrx_host_allocator_system(), &runtime)));
    const hrx_device_create_params_t params = {.uri = "task://"};
    hrx_status_t status = hrx_device_group_create(runtime, 1, &params, &group_);
    hrx_runtime_release(runtime);
    IREE_ASSERT_OK(HRX_CALL(status));
    hrx_device_t device = hrx_device_group_get_device(group_, 0);
    device_entry_.hrx_device = device;
    device_entry_.hal_device = hrx_device_hal(device);
    IREE_ASSERT_OK(iree_hal_streaming_device_initialize_queue_pool(
        &device_entry_, iree_allocator_system()));
    iree_slim_mutex_initialize(&device_entry_.primary_context_mutex);
    iree_slim_mutex_initialize(&device_entry_.graph_memory_mutex);
    iree_arena_block_pool_initialize(64 * 1024, iree_allocator_system(),
                                     &device_entry_.block_pool);
    IREE_ASSERT_OK(iree_hal_streaming_context_create(
        &device_entry_,
        {.scheduling_mode = IREE_HAL_STREAMING_SCHEDULING_MODE_AUTO},
        iree_allocator_system(), &context_));
  }

  void TearDown() override {
    iree_hal_streaming_context_release(context_);
    iree_hal_streaming_queue_pool_release(device_entry_.queue_pool);
    iree_arena_block_pool_deinitialize(&device_entry_.block_pool);
    iree_slim_mutex_deinitialize(&device_entry_.graph_memory_mutex);
    iree_slim_mutex_deinitialize(&device_entry_.primary_context_mutex);
    hrx_device_group_release(group_);
    group_ = nullptr;
  }

  // CPU registry entry borrowed by the context until synchronous teardown.
  iree_hal_streaming_device_t device_entry_ = {};
  // Real context shared by independent application threads and streams.
  iree_hal_streaming_context_t* context_ = nullptr;
};

TEST_F(StreamTest, ConcurrentFirstUseAndCompletion) {
  constexpr size_t kThreadCount = 8;
  std::barrier<> start(static_cast<std::ptrdiff_t>(kThreadCount));
  std::array<iree_hal_streaming_stream_t*, kThreadCount> streams = {};
  std::array<std::thread, kThreadCount> threads;
  for (size_t i = 0; i < kThreadCount; ++i) {
    threads[i] = std::thread([&, i] {
      start.arrive_and_wait();
      IREE_ASSERT_OK(iree_hal_streaming_stream_create(
          context_, /*queue_params=*/nullptr,
          IREE_HAL_STREAMING_STREAM_FLAG_NON_BLOCKING, 0,
          iree_allocator_system(), &streams[i]));

      // A rejected launch still validates admission on the stream.
      // No executable is needed to exercise concurrent launch admission.
      iree_hal_streaming_symbol_t symbol = {
          .type = IREE_HAL_STREAMING_SYMBOL_TYPE_GLOBAL,
      };
      const iree_hal_streaming_dispatch_params_t params = {};
      IREE_EXPECT_STATUS_IS(
          IREE_STATUS_INVALID_ARGUMENT,
          iree_hal_streaming_launch_kernel(&symbol, &params, streams[i]));

      // Submit a real canonical barrier and join its queue completion.
      // Independent streams must publish and complete independent HRX points.
      IREE_ASSERT_OK(
          HRX_CALL(hrx_stream_barrier(streams[i]->hrx_stream, nullptr)));
      IREE_ASSERT_OK(iree_hal_streaming_stream_flush(streams[i]));
      IREE_ASSERT_OK(iree_hal_streaming_stream_synchronize_flushed(streams[i]));
      hrx_timeline_point_t position;
      IREE_ASSERT_OK(HRX_CALL(
          hrx_stream_get_timeline_position(streams[i]->hrx_stream, &position)));
      EXPECT_EQ(1u, position.value);
      bool complete = false;
      IREE_ASSERT_OK(
          HRX_CALL(hrx_stream_query(streams[i]->hrx_stream, &complete)));
      EXPECT_TRUE(complete);
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  for (auto* stream : streams) {
    iree_hal_streaming_stream_release(stream);
  }
}

TEST_F(StreamTest, LargeStreamFanInUsesCallerOwnedWaitStorage) {
  constexpr size_t kSourceCount = 9;
  std::array<iree_hal_streaming_stream_t*, kSourceCount> sources = {};
  iree_hal_streaming_stream_t* destination = nullptr;
  ScopeExit cleanup([&] {
    iree_hal_streaming_stream_release(destination);
    for (auto* source : sources) {
      iree_hal_streaming_stream_release(source);
    }
  });

  IREE_ASSERT_OK(iree_hal_streaming_stream_create(
      context_, /*queue_params=*/nullptr,
      IREE_HAL_STREAMING_STREAM_FLAG_NON_BLOCKING, /*priority=*/0,
      iree_allocator_system(), &destination));
  for (auto& source : sources) {
    IREE_ASSERT_OK(iree_hal_streaming_stream_create(
        context_, /*queue_params=*/nullptr,
        IREE_HAL_STREAMING_STREAM_FLAG_NON_BLOCKING, /*priority=*/0,
        iree_allocator_system(), &source));
    IREE_ASSERT_OK(HRX_CALL(hrx_stream_barrier(source->hrx_stream, nullptr)));
  }

  IREE_ASSERT_OK(iree_hal_streaming_stream_wait_streams(
      destination, sources.data(), sources.size()));
  hrx_timeline_point_t destination_position = {};
  IREE_ASSERT_OK(HRX_CALL(hrx_stream_get_timeline_position(
      destination->hrx_stream, &destination_position)));
  EXPECT_EQ(1u, destination_position.value);
  IREE_ASSERT_OK(iree_hal_streaming_stream_synchronize(destination));
}

TEST_F(StreamTest, ConcurrentDependencyRollbackPreservesAcceptedReservation) {
  std::array<iree_hal_streaming_stream_t*, 4> streams = {};
  ScopeExit cleanup([&] {
    for (auto* stream : streams) {
      iree_hal_streaming_stream_release(stream);
    }
  });
  for (auto& stream : streams) {
    IREE_ASSERT_OK(iree_hal_streaming_stream_create(
        context_, /*queue_params=*/nullptr,
        IREE_HAL_STREAMING_STREAM_FLAG_NON_BLOCKING, /*priority=*/0,
        iree_allocator_system(), &stream));
  }
  iree_hal_streaming_stream_t* destination = streams[0];
  iree_hal_streaming_stream_t* source = streams[1];
  iree_hal_streaming_stream_t* rejected_gate = streams[2];
  iree_hal_streaming_stream_t* accepted_gate = streams[3];
  IREE_ASSERT_OK(HRX_CALL(hrx_stream_barrier(source->hrx_stream, nullptr)));

  // Hold each second source after both calls reserve the same first-source
  // dependency. Releasing the rejected call first exercises rollback while the
  // accepted call still owns its reservation.
  iree_slim_mutex_lock(&rejected_gate->mutex);
  rejected_gate->capture_status = IREE_HAL_STREAMING_CAPTURE_STATUS_ACTIVE;
  iree_slim_mutex_lock(&accepted_gate->mutex);
  iree_status_code_t rejected_status_code = IREE_STATUS_OK;
  iree_status_code_t accepted_status_code = IREE_STATUS_OK;
  const std::array<iree_hal_streaming_stream_t*, 2> rejected_sources = {
      source, rejected_gate};
  const std::array<iree_hal_streaming_stream_t*, 2> accepted_sources = {
      source, accepted_gate};
  std::thread rejected_thread([&] {
    rejected_status_code =
        iree_status_consume_code(iree_hal_streaming_stream_wait_streams(
            destination, rejected_sources.data(), rejected_sources.size()));
  });
  std::thread accepted_thread([&] {
    accepted_status_code =
        iree_status_consume_code(iree_hal_streaming_stream_wait_streams(
            destination, accepted_sources.data(), accepted_sources.size()));
  });

  for (;;) {
    iree_slim_mutex_lock(&destination->mutex);
    const bool both_reserved =
        destination->memory_reuse_dependency_count == 1 &&
        destination->memory_reuse_dependencies[0].source_stream_id ==
            source->stream_id &&
        destination->memory_reuse_dependencies[0].pending_reservation_count ==
            2;
    iree_slim_mutex_unlock(&destination->mutex);
    if (both_reserved) {
      break;
    }
    std::this_thread::yield();
  }

  iree_slim_mutex_unlock(&rejected_gate->mutex);
  rejected_thread.join();
  EXPECT_EQ(rejected_status_code, IREE_STATUS_FAILED_PRECONDITION);

  iree_slim_mutex_unlock(&accepted_gate->mutex);
  accepted_thread.join();
  ASSERT_EQ(accepted_status_code, IREE_STATUS_OK);
  EXPECT_TRUE(iree_hal_streaming_stream_has_memory_reuse_dependency(
      destination, source->stream_id, /*source_timeline_value=*/1));
  iree_slim_mutex_lock(&rejected_gate->mutex);
  rejected_gate->capture_status = IREE_HAL_STREAMING_CAPTURE_STATUS_NONE;
  iree_slim_mutex_unlock(&rejected_gate->mutex);
}

}  // namespace
