// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_STORAGE_MEMORY_TEST_FIXTURE_H_
#define LOOM_RUNTIME_STORAGE_MEMORY_TEST_FIXTURE_H_

#include <array>
#include <atomic>
#include <memory>
#include <thread>
#include <vector>

#include "iree/async/frontier_tracker.h"
#include "iree/base/threading/notification.h"
#include "iree/hal/memory/fixed_block_pool.h"
#include "iree/hal/memory/tlsf_pool.h"
#include "iree/hal/testing/deferred_pool.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/runtime/device/device.h"
#include "loom/runtime/execution/execution.h"
#include "loom/runtime/execution/queues.h"
#include "loom/runtime/execution/workspace.h"
#include "loom/runtime/storage/memory.h"
#include "loom/runtime/storage/virtual_pool.h"
#include "loom/runtime/testing/device.h"
#include "loom/runtime/testing/mapping_queue.h"
#include "loom/runtime/testing/native_allocator.h"

namespace loom_runtime::testing::memory {

constexpr uint64_t kMemoryTestSlabSize = 2 * 1024 * 1024;

class MemoryTestEnvironment : public ::testing::Environment {
 public:
  void SetUp() override {
    loom_runtime_host_t* host = nullptr;
    iree_hal_driver_t* driver = nullptr;
    auto status = loom_runtime_host_create(1, nullptr, nullptr,
                                           iree_allocator_system(), &host);
    if (iree_status_is_ok(status)) {
      status = loom_runtime_test_driver_acquire(host, &driver);
    }
    if (iree_status_is_ok(status)) {
      const loom_runtime_device_options_t options = {
          .driver = driver,
          .uri = loom_runtime_test_device()->device_uri,
      };
      const loom_runtime_pool_options_t pool_options = {
          .elastic = true,
          .weight_slab_size = kMemoryTestSlabSize,
          .state_slab_size = kMemoryTestSlabSize / 4,
          .memory_limit = 3 * kMemoryTestSlabSize,
      };
      status = loom_runtime_device_group_allocate(host, 1, &options,
                                                  native.allocator(), &group);
      if (iree_status_is_ok(status)) {
        loom_runtime_pool_t* pool = nullptr;
        status = loom_runtime_device_group_create_pool(
            group, {IREE_SV("pool"), 1}, &pool_options, &pool);
      }
      if (iree_status_is_ok(status)) {
        const loom_runtime_pool_options_t fixed_options = {};
        status = loom_runtime_device_group_create_pool(
            group, {IREE_SV("fixed"), 1}, &fixed_options, &fixed);
      }
    }
    iree_hal_driver_release(driver);
    loom_runtime_host_release(host);
    IREE_ASSERT_OK(status);
    IREE_ASSERT_OK(native.Observe(loom_runtime_device_group_at(group, 0),
                                  loom_runtime_device_group_pool_at(group, 0)));
  }

  void TearDown() override {
    IREE_EXPECT_OK(loom_runtime_device_group_free(group));
    group = nullptr;
    native.AwaitReleased();
  }

  // Allocator dependency retained through all asynchronous device cleanup.
  loom_runtime::testing::NativeAllocator native;
  // One native device shared by all cases; pools and reservations are per case.
  loom_runtime_device_group_t* group = nullptr;
  // Fixed storage registered alongside the shared elastic pool.
  loom_runtime_pool_t* fixed = nullptr;
};

extern MemoryTestEnvironment* const memory_test_environment;

class MemoryTest : public ::testing::Test {
 protected:
  void SetUp() override {
    group = memory_test_environment->group;
    device = loom_runtime_device_group_at(group, 0);
    storage_owner = loom_runtime_device_group_pool_at(group, 0);
    ASSERT_NO_FATAL_FAILURE(SetUpPool());
    IREE_ASSERT_OK(loom_runtime_device_create_execution(device, storage_owner,
                                                        &execution));
  }

  virtual void SetUpPool() { UseBacking(false, 3 * kSlabSize, nullptr); }

  void TearDown() override {
    if (deferred_backing) {
      deferred_backing->ResumeAcquisitions();
      deferred_backing->CompleteReturns();
    }
    iree_hal_buffer_release(workspace);
    if (virtual_pool) {
      const auto frontier = loom_runtime_execution_frontier(execution);
      for (size_t i = 0; i < IREE_ARRAYSIZE(frontier.semaphores); ++i) {
        iree_status_ignore(loom_runtime_virtual_pool_wait(
            virtual_pool, frontier.semaphores[i], frontier.values[i]));
      }
      AwaitVirtualPool();
    }
    if (execution) {
      IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
    }
    if (virtual_workspace) {
      loom_runtime_execution_release(execution);
      execution = nullptr;
      loom_runtime_workspace_release(virtual_workspace);
      virtual_workspace = nullptr;
    }
    IREE_EXPECT_OK(loom_runtime_test_workspace_await_idle(
        loom_runtime_pool_workspace(storage_owner)));
    if (logical_pool) {
      // Raw queue captures can retire after timeline readiness.
      while (iree_atomic_ref_count_load(&logical_pool->resource.ref_count) >
             1) {
        loom_runtime_workspace_statistics(
            loom_runtime_pool_workspace(storage_owner));
        std::this_thread::yield();
      }
      iree_hal_pool_release(logical_pool);
    }
    IREE_ASSERT_OK(loom_runtime_virtual_pool_free(virtual_pool));
    if (arena) {
      for (auto* buffer : {first, second, third}) {
        if (buffer) {
          IREE_ASSERT_OK(Trim(buffer));
        }
      }
    }
    IREE_ASSERT_OK(loom_runtime_virtual_buffer_free(first));
    IREE_ASSERT_OK(loom_runtime_virtual_buffer_free(second));
    IREE_ASSERT_OK(loom_runtime_virtual_buffer_free(third));
    loom_runtime_memory_arena_free(arena);
    if (pool) {
      loom_runtime_memory_pool_trim(pool, 0);
      // Intentional failure cases retain their original status while native
      // disposal still reaches its physical capacity boundary.
      iree_status_ignore(loom_runtime_memory_pool_await(pool));
      const auto statistics = loom_runtime_memory_pool_statistics(pool);
      EXPECT_EQ(statistics.committed_bytes, 0u);
      if (owned_pool) {
        EXPECT_EQ(statistics.reserved_bytes, 0u);
      } else {
        // Shared allocators retain empty addresses across cases, but every
        // model-owned reservation must have returned before pool teardown.
        EXPECT_FALSE(loom_runtime_pool_is_in_use(storage_owner));
      }
    }
    loom_runtime_memory_pool_free(owned_pool);
    iree_hal_pool_release(deferred_backing);
    mapping_queue.Reset();
    loom_runtime_execution_release(execution);
    IREE_EXPECT_OK(loom_runtime_test_pool_trim_and_drain(storage_owner, 0));
  }

  void UseDeferredBacking(uint64_t limit_bytes = 3 * kSlabSize,
                          iree_hal_queue_t* queue = nullptr,
                          bool distinct_classes = false) {
    UseBacking(true, limit_bytes, queue,
               distinct_classes ? kSlabSize / 4 : kSlabSize);
  }

  void UseBacking(bool deferred, uint64_t limit_bytes, iree_hal_queue_t* queue,
                  uint64_t state_slab_size = kSlabSize / 4,
                  uint64_t state_mapping_size = 0,
                  const iree_hal_pool_allocation_limits_t* limits = nullptr) {
    // Selection happens before this case allocates any reservations.
    loom_runtime_memory_pool_free(owned_pool);
    owned_pool = nullptr;
    pool = nullptr;
    const auto host_allocator = native.allocator();
    const auto* dispatch =
        iree_hal_queue_family(loom_runtime_device_dispatch_queue(device));
    if (!queue) {
      queue = loom_runtime_device_transfer_queue(device);
    }
    const auto* transfer = iree_hal_queue_family(queue);
    iree_hal_pool_family_access_t families[] = {
        {
            .family = dispatch,
            .usage =
                IREE_HAL_BUFFER_USAGE_STORAGE | IREE_HAL_BUFFER_USAGE_TRANSFER,
            .interfaces = UINT64_C(1)
                          << IREE_HAL_BUFFER_INTERFACE_MAPPING_SOURCE,
        },
        {
            .family = transfer,
            .usage = IREE_HAL_BUFFER_USAGE_TRANSFER,
            .interfaces = UINT64_C(1)
                          << IREE_HAL_BUFFER_INTERFACE_MAPPING_SOURCE,
        },
    };
    const iree_hal_pool_scope_t scope = {
        .family_count = dispatch == transfer ? 1u : 2u,
        .families = families,
    };
    auto* hal_group = loom_runtime_device_group(device);
    iree_hal_pool_t* backing = nullptr;
    iree_hal_slab_pool_options_t options;
    iree_hal_slab_pool_options_initialize(&options);
    IREE_ASSERT_OK(iree_hal_slab_pool_create(hal_group, scope, &options,
                                             host_allocator, &backing));
    if (deferred) {
      auto status = iree::hal::testing::DeferredBackingPool::Create(
          backing, &deferred_backing);
      iree_hal_pool_release(backing);
      IREE_ASSERT_OK(status);
      if (limits) {
        deferred_backing->capabilities.allocation_limits = limits;
      }
      backing = deferred_backing;
      iree_hal_pool_retain(backing);
    }
    for (auto& family : families) {
      family.interfaces = 0;
    }
    auto status = iree_hal_virtual_buffer_query_capabilities(
        hal_group, scope, {1, &backing}, host_allocator,
        &reservation_capabilities);
    loom_runtime_memory_geometry_t geometries[2] = {};
    if (iree_status_is_ok(status)) {
      status = loom_runtime_memory_pool_query_geometry(
          &reservation_capabilities, backing, kSlabSize, &geometries[0]);
    }
    if (iree_status_is_ok(status)) {
      status = loom_runtime_memory_pool_query_geometry(
          &reservation_capabilities, backing, state_slab_size, &geometries[1]);
      if (iree_status_is_ok(status)) {
        geometries[1].mapping_size = state_mapping_size
                                         ? state_mapping_size
                                         : geometries[1].minimum_size;
      }
    }
    if (iree_status_is_ok(status)) {
      status = loom_runtime_memory_pool_allocate(
          hal_group, scope, backing, queue, geometries[0], geometries[1],
          {.limit_bytes = limit_bytes}, host_allocator, &owned_pool);
    }
    iree_hal_pool_release(backing);
    IREE_ASSERT_OK(status);
    pool = owned_pool;
  }

  void RoundTrip(iree_hal_buffer_t* buffer, uint64_t offset, uint32_t value) {
    std::array<uint32_t, 64> observed = {};
    const iree_hal_fill_region_t operations_region_0 = {
        .row_length = sizeof(observed),
        .row_count = 1,
        .slice_count = 1,
    };
    const iree_hal_transfer_region_t operations_region_1 = {
        .row_length = sizeof(observed),
        .row_count = 1,
        .slice_count = 1,
    };
    const iree_hal_transfer_operation_t operations[] = {
        {
            .type = IREE_HAL_TRANSFER_OPERATION_TYPE_FILL,
            .fill =
                {
                    .target_buffer = buffer,
                    .target_offset = offset,
                    .region = &operations_region_0,
                    .pattern = &value,
                    .pattern_length = sizeof(value),
                },
        },
        {
            .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
            .download =
                {
                    .source_buffer = buffer,
                    .source_offset = offset,
                    .target = observed.data(),
                    .region = &operations_region_1,
                },
        },
    };
    uint64_t completion = 0;
    IREE_ASSERT_OK(
        loom_runtime_execution_transfer(execution, 1, operations, &completion));
    IREE_ASSERT_OK(loom_runtime_execution_transfer(execution, 1, operations + 1,
                                                   &completion));
    if (virtual_pool && !virtual_workspace) {
      const auto frontier = loom_runtime_execution_frontier(execution);
      IREE_ASSERT_OK(loom_runtime_virtual_pool_wait(
          virtual_pool, frontier.semaphores[0], completion));
    } else {
      IREE_ASSERT_OK(loom_runtime_execution_wait(execution, completion));
    }
    for (const auto word : observed) {
      EXPECT_EQ(word, value);
    }
  }

  iree_status_t Trim(loom_runtime_virtual_buffer_t* buffer, uint64_t offset = 0,
                     uint64_t length = IREE_HAL_WHOLE_BUFFER) {
    return loom_runtime_test_buffer_trim(pool, buffer, offset, length);
  }

  void CreateVirtualPool(bool with_workspace = false) {
    IREE_ASSERT_OK(loom_runtime_virtual_pool_allocate(
        pool, loom_runtime_pool_weight_geometry(storage_owner),
        iree_allocator_system(), &virtual_pool));
    if (with_workspace) {
      IREE_ASSERT_OK(loom_runtime_workspace_create_from_virtual(
          loom_runtime_device_group(device), virtual_pool,
          iree_allocator_system(), &virtual_workspace));
      loom_runtime_execution_queues_t* queues = nullptr;
      IREE_ASSERT_OK(loom_runtime_execution_queues_create(
          iree_hal_queue_family(loom_runtime_device_dispatch_queue(device)),
          iree_hal_queue_family(loom_runtime_device_transfer_queue(device)),
          iree_allocator_system(), &queues));
      loom_runtime_execution_release(execution);
      execution = nullptr;
      auto status = loom_runtime_execution_create(
          queues, virtual_workspace, iree_allocator_system(), &execution);
      loom_runtime_execution_queues_release(queues);
      IREE_ASSERT_OK(status);
      IREE_ASSERT_OK(loom_runtime_workspace_acquire_pool(virtual_workspace,
                                                         &logical_pool));
      return;
    }
    const iree_hal_tlsf_pool_options_t options = {
        .tlsf_options = {.range_length = kSlabSize, .alignment = 256},
    };
    IREE_ASSERT_OK(iree_hal_tlsf_pool_create(
        loom_runtime_virtual_pool_handle(virtual_pool), &options,
        iree_allocator_system(), &logical_pool));
  }

  void AwaitVirtualPool() {
    iree_notification_t notification;
    iree_notification_initialize(&notification);
    const loom_runtime_wake_callback_t wake = {
        [](void* user_data) {
          iree_notification_post(static_cast<iree_notification_t*>(user_data),
                                 IREE_ALL_WAITERS);
        },
        &notification};
    const auto previous =
        loom_runtime_memory_pool_set_observer(pool, wake.wake, wake.user_data);
    loom_runtime_virtual_pool_set_observer(virtual_pool, wake);
    iree_status_t status = iree_ok_status();
    bool pending = true;
    while (pending && iree_status_is_ok(status)) {
      const auto token = iree_notification_prepare_wait(&notification);
      status = loom_runtime_virtual_pool_advance(virtual_pool);
      pending = loom_runtime_virtual_pool_is_pending(virtual_pool);
      if (pending && iree_status_is_ok(status)) {
        iree_notification_commit_wait(&notification, token, IREE_DURATION_ZERO,
                                      IREE_TIME_INFINITE_FUTURE);
      } else {
        iree_notification_cancel_wait(&notification);
      }
    }
    loom_runtime_virtual_pool_set_observer(virtual_pool, {});
    loom_runtime_memory_pool_set_observer(pool, previous.wake,
                                          previous.user_data);
    iree_notification_deinitialize(&notification);
    IREE_EXPECT_OK(status);
  }

  void CheckRetained(iree_hal_buffer_t* buffer, uint64_t offset,
                     uint32_t value) {
    std::array<uint32_t, 64> observed = {};
    const iree_hal_transfer_region_t download_region = {
        .row_length = sizeof(observed),
        .row_count = 1,
        .slice_count = 1,
    };
    const iree_hal_transfer_operation_t download = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
        .download =
            {
                .source_buffer = buffer,
                .source_offset = offset,
                .target = observed.data(),
                .region = &download_region,
            },
    };
    uint64_t completion = 0;
    IREE_ASSERT_OK(
        loom_runtime_execution_transfer(execution, 1, &download, &completion));
    IREE_ASSERT_OK(loom_runtime_execution_wait(execution, completion));
    for (const auto word : observed) {
      EXPECT_EQ(word, value);
    }
  }

  // Process-owned allocator dependency shared by the native device and pools.
  loom_runtime::testing::NativeAllocator& native =
      memory_test_environment->native;
  // Optional mapping dependency outliving the private pool's native cleanup.
  MappingQueue mapping_queue;
  // Per-case physical owner, isolating statistics and terminal pool failures.
  loom_runtime_memory_pool_t* owned_pool = nullptr;
  // Optional shared address interval, outliving every independently owned
  // range.
  loom_runtime_memory_arena_t* arena = nullptr;
  // Optional adapter retaining real parent tokens beyond logical completion.
  iree::hal::testing::DeferredBackingPool* deferred_backing = nullptr;
  // Shared production workspace, outliving its execution's raw root captures.
  loom_runtime_workspace_t* virtual_workspace = nullptr;
  // Coarse physical slabs, independent of logical KV block size.
  static constexpr uint64_t kSlabSize = kMemoryTestSlabSize;
  // Offset deliberately crossing the 32-bit byte-address boundary.
  static constexpr uint64_t kHighOffset = (uint64_t{1} << 32) + 512;
  // Borrowed process-owned group enclosing all native device resources.
  loom_runtime_device_group_t* group = nullptr;
  // Borrowed device record within the application group.
  loom_runtime_device_t* device = nullptr;
  // Shared test storage owner, independent of its execution record.
  loom_runtime_pool_t* storage_owner = nullptr;
  // Owned model timeline for transfers and workspace allocations.
  loom_runtime_execution_t* execution = nullptr;
  // One physical budget shared by the independent reservations.
  loom_runtime_memory_pool_t* pool = nullptr;
  // Native address geometry qualified against the private pool's real source.
  iree_hal_virtual_buffer_capabilities_t reservation_capabilities = {};
  // Independent accounting groups competing for the same physical budget.
  std::array<loom_runtime_storage_statistics_t, 3> statistics = {};
  // First model-like reservation with independently owned sparse backing.
  loom_runtime_virtual_buffer_t* first = nullptr;
  // Independent reservation competing for the same physical budget.
  loom_runtime_virtual_buffer_t* second = nullptr;
  // Concurrent third model sharing physical capacity with the second.
  loom_runtime_virtual_buffer_t* third = nullptr;
  // Private command allocation retained until its queue release is submitted.
  iree_hal_buffer_t* workspace = nullptr;
  // Queue-facing source whose cold work advances on this test's owner.
  loom_runtime_virtual_pool_t* virtual_pool = nullptr;
  // Persistent logical allocator above virtual_pool.
  iree_hal_pool_t* logical_pool = nullptr;
};

// These cases hold a native allocation worker while other device work proceeds.
// Task devices share that worker with execution, so their composition excludes
// this fixture instead of blocking the sole CPU worker needed for progress.
using DedicatedNativeWorkerMemoryTest = MemoryTest;

// Device-wide trim and group ownership use the real device-owned pool. Other
// cases isolate their statistics and intentional failures in private pools.
class DeviceMemoryTest : public MemoryTest {
 protected:
  void SetUpPool() override { pool = loom_runtime_pool_memory(storage_owner); }
};

}  // namespace loom_runtime::testing::memory

#endif  // LOOM_RUNTIME_STORAGE_MEMORY_TEST_FIXTURE_H_
