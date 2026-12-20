// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <algorithm>
#include <utility>

#include "loom/runtime/storage/memory_test_fixture.h"

namespace {

using loom_runtime::testing::memory::MemoryTest;

TEST_F(MemoryTest, PendingCommitChargesBudgetAndLeavesPublishedStorageUsable) {
  ASSERT_NO_FATAL_FAILURE(UseDeferredBacking());
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate(
      pool, loom_runtime_pool_weight_geometry(storage_owner), 3 * kSlabSize,
      256, &statistics[0], &first));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate(
      pool, loom_runtime_pool_weight_geometry(storage_owner), kSlabSize, 256,
      &statistics[1], &second));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_commit(first, 0, kSlabSize));
  RoundTrip(loom_runtime_virtual_buffer_handle(first), 0, 0x12345678);
  iree_hal_semaphore_t* ready = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      loom_runtime_device_handle(device), IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &ready));
  // Reclamation receives the same total-backing target before and after
  // publication. The policy may collect completions while deciding what to
  // evict; a target discounted by an earlier pending snapshot is unstable.
  loom_runtime_memory_pool_set_reclaimer(
      pool, {nullptr, [](void*, uint64_t target_bytes) -> iree_status_t {
               EXPECT_EQ(target_bytes, 2 * kSlabSize);
               return iree_ok_status();
             }});
  loom_runtime_memory_operation_t* operation = nullptr;
  {
    deferred_backing->defer = true;
    const loom_runtime_memory_range_t ranges[] = {
        {first, kSlabSize, 2 * kSlabSize},
        {first, kSlabSize + 256, kSlabSize},
    };
    loom_runtime_memory_admission_t commit_admission;
    IREE_EXPECT_OK(loom_runtime_memory_pool_commit_async(
        pool, IREE_ARRAYSIZE(ranges), ranges, ready, 1, &commit_admission,
        &operation));
    EXPECT_EQ(commit_admission, LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE);
    deferred_backing->WaitForAcquisition();
    EXPECT_FALSE(loom_runtime_memory_operation_is_complete(operation));
    const auto pending = loom_runtime_memory_pool_statistics(pool);
    EXPECT_EQ(pending.committed_bytes, kSlabSize);
    EXPECT_EQ(pending.pending_bytes, 2 * kSlabSize);
    EXPECT_EQ(statistics[0].pending_bytes, 2 * kSlabSize);
    const loom_runtime_memory_range_t other = {second, 0, kSlabSize};
    bool admitted = false;
    IREE_EXPECT_OK(
        loom_runtime_memory_pool_try_commit(pool, 1, &other, &admitted));
    EXPECT_FALSE(admitted);
    // Native work already backed by a different range remains executable while
    // commitment is held. No source-file readiness or queue ordering is mocked.
    CheckRetained(loom_runtime_virtual_buffer_handle(first), 0, 0x12345678);
    deferred_backing->ResumeAcquisitions();
  }
  IREE_ASSERT_OK(iree_hal_semaphore_wait(ready, 1, iree_infinite_timeout(),
                                         IREE_ASYNC_WAIT_FLAG_NONE));
  EXPECT_TRUE(loom_runtime_memory_operation_is_complete(operation));
  IREE_EXPECT_OK(loom_runtime_memory_pool_query_status(pool));
  const auto completed = loom_runtime_memory_pool_statistics(pool);
  EXPECT_EQ(completed.committed_bytes, 3 * kSlabSize);
  EXPECT_EQ(completed.pending_bytes, 0u);
  loom_runtime_memory_admission_t admission;
  IREE_ASSERT_OK(loom_runtime_memory_pool_prepare(
      pool, {.weight_bytes = kSlabSize}, &admission));
  EXPECT_EQ(admission, LOOM_RUNTIME_MEMORY_ADMISSION_CAPACITY);
  loom_runtime_memory_pool_set_reclaimer(pool, {});
  RoundTrip(loom_runtime_virtual_buffer_handle(first), 2 * kSlabSize,
            0x87654321);
  loom_runtime_memory_operation_free(operation);
  operation = nullptr;
  // Already-backed requests signal readiness without another acquisition and
  // consume no additional budget.
  {
    deferred_backing->defer = true;
    const loom_runtime_memory_range_t range = {first, kSlabSize, kSlabSize};
    loom_runtime_memory_admission_t commit_admission;
    IREE_EXPECT_OK(loom_runtime_memory_pool_commit_async(
        pool, 1, &range, ready, 2, &commit_admission, &operation));
    EXPECT_EQ(commit_admission, LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE);
    EXPECT_EQ(operation, nullptr);
    uint64_t value = 0;
    IREE_EXPECT_OK(iree_hal_semaphore_query(ready, &value));
    EXPECT_EQ(value, 2u);
    EXPECT_EQ(deferred_backing->PendingRequestCount(), 0u);
    deferred_backing->ResumeAcquisitions();
  }
  iree_hal_semaphore_release(ready);
}

TEST_F(MemoryTest, FailedReadinessDoesNotReleaseNativeOperationOwnership) {
  ASSERT_NO_FATAL_FAILURE(UseDeferredBacking());
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate(
      pool, loom_runtime_pool_weight_geometry(storage_owner), 2 * kSlabSize,
      256, &statistics[0], &first));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate(
      pool, loom_runtime_pool_weight_geometry(storage_owner), kSlabSize, 256,
      &statistics[1], &second));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_commit(second, 0, kSlabSize));
  RoundTrip(loom_runtime_virtual_buffer_handle(second), 0, 0x12345678);
  iree_hal_semaphore_t* ready = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      loom_runtime_device_handle(device), IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &ready));
  loom_runtime_memory_operation_t* operation = nullptr;
  {
    deferred_backing->defer = true;
    const loom_runtime_memory_range_t range = {first, 0, kSlabSize};
    loom_runtime_memory_admission_t commit_admission;
    IREE_EXPECT_OK(loom_runtime_memory_pool_commit_async(
        pool, 1, &range, ready, 1, &commit_admission, &operation));
    EXPECT_EQ(commit_admission, LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE);
    deferred_backing->WaitForAcquisition();
    // A failed timeline can be observed before an accepted native producer has
    // even started. It is not permission to destroy its reservation or job.
    iree_hal_semaphore_fail(
        ready, iree_make_status(IREE_STATUS_CANCELLED, "cancelled timeline"));
    uint64_t value = 0;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_CANCELLED,
                          iree_hal_semaphore_query(ready, &value));
    EXPECT_FALSE(loom_runtime_memory_operation_is_complete(operation));
    EXPECT_EQ(loom_runtime_memory_pool_statistics(pool).pending_bytes,
              kSlabSize);
    CheckRetained(loom_runtime_virtual_buffer_handle(second), 0, 0x12345678);
    deferred_backing->ResumeAcquisitions();
  }
  loom_runtime_memory_operation_await(operation);
  EXPECT_TRUE(loom_runtime_memory_operation_is_complete(operation));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_CANCELLED,
                        loom_runtime_memory_operation_query_status(operation));
  IREE_EXPECT_OK(loom_runtime_memory_pool_query_status(pool));
  uint64_t value = 0;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_CANCELLED,
                        iree_hal_semaphore_query(ready, &value));
  const auto memory = loom_runtime_memory_pool_statistics(pool);
  EXPECT_EQ(memory.committed_bytes, 2 * kSlabSize);
  EXPECT_EQ(memory.pending_bytes, 0u);
  loom_runtime_memory_operation_free(operation);
  iree_hal_semaphore_release(ready);
  IREE_ASSERT_OK(
      loom_runtime_virtual_buffer_commit(first, kSlabSize, kSlabSize));
  RoundTrip(loom_runtime_virtual_buffer_handle(first), kSlabSize, 0x87654321);
  CheckRetained(loom_runtime_virtual_buffer_handle(second), 0, 0x12345678);
}

TEST_F(MemoryTest, DisjointMappingsFollowTheirReservationNotTheSharedPool) {
  mapping_queue.Initialize(loom_runtime_device_transfer_queue(device));
  ASSERT_NO_FATAL_FAILURE(UseBacking(false, 4 * kSlabSize, &mapping_queue));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate(
      pool, loom_runtime_pool_weight_geometry(storage_owner), 3 * kSlabSize,
      256, &statistics[0], &first));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate(
      pool, loom_runtime_pool_weight_geometry(storage_owner), kSlabSize, 256,
      &statistics[1], &second));
  // Captures borrow private semaphores from the operations kept alive below.
  mapping_queue.observe_mappings = true;
  const std::pair<bool, bool> transitions[] = {
      {false, false}, {false, true}, {true, false}};
  for (auto [release_first, release_next] : transitions) {
    if (release_first || release_next) {
      IREE_ASSERT_OK(loom_runtime_virtual_buffer_commit(first, 0, kSlabSize));
    }
    loom_runtime::testing::MappingQueue::Gate gate;
    IREE_ASSERT_OK(gate.Arm(mapping_queue));
    mapping_queue.ClearMappings();
    loom_runtime_memory_operation_t* operations[3] = {};
    loom_runtime_memory_admission_t admission;
    if (release_first) {
      const loom_runtime_memory_range_t release = {first, 0, kSlabSize};
      IREE_ASSERT_OK(loom_runtime_memory_pool_trim_async(
          pool, 1, &release, nullptr, 0, &operations[0]));
    } else {
      const loom_runtime_memory_range_t range = {first, kSlabSize, kSlabSize};
      IREE_ASSERT_OK(loom_runtime_memory_pool_commit_async(
          pool, 1, &range, nullptr, 0, &admission, &operations[0]));
      ASSERT_EQ(admission, LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE);
    }
    mapping_queue.WaitForMappings(1);
    if (release_next) {
      const loom_runtime_memory_range_t release = {first, 0, kSlabSize};
      IREE_ASSERT_OK(loom_runtime_memory_pool_trim_async(
          pool, 1, &release, nullptr, 0, &operations[1]));
    } else {
      const loom_runtime_memory_range_t next = {first, 2 * kSlabSize,
                                                kSlabSize};
      IREE_ASSERT_OK(loom_runtime_memory_pool_commit_async(
          pool, 1, &next, nullptr, 0, &admission, &operations[1]));
      ASSERT_EQ(admission, LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE);
    }
    auto mappings = mapping_queue.WaitForMappings(2);
    EXPECT_NE(std::find(mappings[1].waits.begin(), mappings[1].waits.end(),
                        mappings[0].signal),
              mappings[1].waits.end());
    // The predecessor is captured before native allocation; mapping submission
    // after allocation must still carry the exact target's dependency.
    EXPECT_FALSE(loom_runtime_memory_operation_is_complete(operations[0]));
    const loom_runtime_memory_range_t independent = {second, 0, kSlabSize};
    IREE_ASSERT_OK(loom_runtime_memory_pool_commit_async(
        pool, 1, &independent, nullptr, 0, &admission, &operations[2]));
    ASSERT_EQ(admission, LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE);
    mappings = mapping_queue.WaitForMappings(3);
    EXPECT_TRUE(mappings[2].waits.empty());
    loom_runtime_memory_operation_await(operations[2]);
    IREE_ASSERT_OK(loom_runtime_memory_operation_query_status(operations[2]));
    loom_runtime_memory_operation_free(operations[2]);
    operations[2] = nullptr;
    // Publishing and freeing the independent operation must unlink it while
    // both older edits remain blocked in the same pool.
    EXPECT_FALSE(loom_runtime_memory_operation_is_complete(operations[0]));
    EXPECT_FALSE(loom_runtime_memory_operation_is_complete(operations[1]));
    RoundTrip(loom_runtime_virtual_buffer_handle(second), 0, 0x12345678);
    gate.Open();
    for (auto* operation : operations) {
      loom_runtime_memory_operation_await(operation);
      IREE_EXPECT_OK(loom_runtime_memory_operation_query_status(operation));
      loom_runtime_memory_operation_free(operation);
    }
    if (!release_first) {
      RoundTrip(loom_runtime_virtual_buffer_handle(first), kSlabSize,
                0xabcdef01);
    }
    if (!release_next) {
      RoundTrip(loom_runtime_virtual_buffer_handle(first), 2 * kSlabSize,
                0x87654321);
    }

    IREE_ASSERT_OK(Trim(first));
    IREE_ASSERT_OK(Trim(second));
  }
  mapping_queue.observe_mappings = false;
}

TEST_F(MemoryTest, ArenaRangesShareMappingOrderButNotPhysicalOwnership) {
  mapping_queue.Initialize(loom_runtime_device_transfer_queue(device));
  ASSERT_NO_FATAL_FAILURE(UseBacking(false, 3 * kSlabSize, &mapping_queue));
  const auto geometry = loom_runtime_pool_weight_geometry(storage_owner);
  IREE_ASSERT_OK(loom_runtime_memory_arena_allocate(pool, geometry,
                                                    2 * kSlabSize, &arena));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate_in_arena(
      arena, kSlabSize, 256, &statistics[0], &first));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate_in_arena(
      arena, kSlabSize, 256, &statistics[1], &second));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate(
      pool, geometry, kSlabSize, 256, &statistics[2], &third));
  loom_runtime::testing::MappingQueue::Gate gate;
  IREE_ASSERT_OK(gate.Arm(mapping_queue));
  mapping_queue.observe_mappings = true;
  loom_runtime_memory_operation_t* operations[3] = {};
  loom_runtime_virtual_buffer_t* buffers[] = {first, second, third};
  for (size_t i = 0; i < 3; ++i) {
    const loom_runtime_memory_range_t range = {buffers[i], 0, kSlabSize};
    loom_runtime_memory_admission_t admission;
    IREE_ASSERT_OK(loom_runtime_memory_pool_commit_async(
        pool, 1, &range, nullptr, 0, &admission, &operations[i]));
    ASSERT_EQ(admission, LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE);
    mapping_queue.WaitForMappings(i + 1);
  }
  const auto mappings = mapping_queue.WaitForMappings(3);
  EXPECT_NE(std::find(mappings[1].waits.begin(), mappings[1].waits.end(),
                      mappings[0].signal),
            mappings[1].waits.end());
  EXPECT_TRUE(mappings[2].waits.empty());
  loom_runtime_memory_operation_await(operations[2]);
  IREE_ASSERT_OK(loom_runtime_memory_operation_query_status(operations[2]));
  EXPECT_FALSE(loom_runtime_memory_operation_is_complete(operations[0]));
  EXPECT_FALSE(loom_runtime_memory_operation_is_complete(operations[1]));
  gate.Open();
  for (auto* operation : operations) {
    loom_runtime_memory_operation_await(operation);
    IREE_EXPECT_OK(loom_runtime_memory_operation_query_status(operation));
    loom_runtime_memory_operation_free(operation);
  }
  mapping_queue.observe_mappings = false;
  RoundTrip(loom_runtime_virtual_buffer_handle(second), 0, 0x12345678);

  IREE_ASSERT_OK(Trim(first));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_free(first));
  first = nullptr;
  EXPECT_EQ(statistics[0].committed_bytes, 0u);
  EXPECT_EQ(statistics[1].committed_bytes, kSlabSize);
  CheckRetained(loom_runtime_virtual_buffer_handle(second), 0, 0x12345678);
}

TEST_F(MemoryTest, TrimmedArenaRangeRecyclesWhilePeerMappingIsPending) {
  mapping_queue.Initialize(loom_runtime_device_transfer_queue(device));
  ASSERT_NO_FATAL_FAILURE(UseBacking(false, 2 * kSlabSize, &mapping_queue));
  const auto geometry = loom_runtime_pool_weight_geometry(storage_owner);
  IREE_ASSERT_OK(loom_runtime_memory_arena_allocate(pool, geometry,
                                                    2 * kSlabSize, &arena));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate_in_arena(
      arena, kSlabSize, 256, &statistics[0], &first));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate_in_arena(
      arena, kSlabSize, 256, &statistics[1], &second));
  const auto original =
      iree_hal_buffer_virtual_view(loom_runtime_virtual_buffer_handle(first));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_commit(first, 0, kSlabSize));

  IREE_ASSERT_OK(Trim(first));
  EXPECT_EQ(statistics[0].committed_bytes, 0u);

  loom_runtime::testing::MappingQueue::Gate gate;
  IREE_ASSERT_OK(gate.Arm(mapping_queue));
  const loom_runtime_memory_range_t range = {second, 0, kSlabSize};
  loom_runtime_memory_admission_t admission;
  loom_runtime_memory_operation_t* operation = nullptr;
  IREE_ASSERT_OK(loom_runtime_memory_pool_commit_async(
      pool, 1, &range, nullptr, 0, &admission, &operation));
  ASSERT_EQ(admission, LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE);
  EXPECT_FALSE(loom_runtime_memory_operation_is_complete(operation));

  // Returning an already trimmed lease must not join the shared target's
  // newer frontier. That mapping belongs to the still-live peer alone.
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_free(first));
  first = nullptr;
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate_in_arena(
      arena, kSlabSize, 256, &statistics[0], &first));
  const auto replacement =
      iree_hal_buffer_virtual_view(loom_runtime_virtual_buffer_handle(first));
  EXPECT_EQ(replacement.root, original.root);
  EXPECT_EQ(replacement.byte_offset, original.byte_offset);
  EXPECT_FALSE(loom_runtime_memory_operation_is_complete(operation));

  gate.Open();
  loom_runtime_memory_operation_await(operation);
  IREE_ASSERT_OK(loom_runtime_memory_operation_query_status(operation));
  loom_runtime_memory_operation_free(operation);
  RoundTrip(loom_runtime_virtual_buffer_handle(second), 0, 0x12345678);
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_commit(first, 0, kSlabSize));
  RoundTrip(loom_runtime_virtual_buffer_handle(first), 0, 0x87654321);
  CheckRetained(loom_runtime_virtual_buffer_handle(second), 0, 0x12345678);
}

TEST_F(MemoryTest, OptionalArenaRangeCanBeRetriedAfterRetirement) {
  ASSERT_NO_FATAL_FAILURE(UseBacking(false, 2 * kSlabSize, nullptr));
  const auto geometry = loom_runtime_pool_weight_geometry(storage_owner);
  IREE_ASSERT_OK(loom_runtime_memory_arena_allocate(pool, geometry,
                                                    2 * kSlabSize, &arena));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate_in_arena(
      arena, 2 * kSlabSize, 256, &statistics[0], &first));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_try_allocate_in_arena(
      arena, kSlabSize, 256, &statistics[1], &second));
  EXPECT_EQ(second, nullptr);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        loom_runtime_virtual_buffer_allocate_in_arena(
                            arena, kSlabSize, 256, &statistics[1], &second));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_free(first));
  first = nullptr;
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_try_allocate_in_arena(
      arena, kSlabSize, 256, &statistics[1], &second));
  ASSERT_NE(second, nullptr);
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_commit(second, 0, kSlabSize));
  RoundTrip(loom_runtime_virtual_buffer_handle(second), 0, 17u);
}

TEST_F(MemoryTest, FailedArenaEditRequiresOwnerDetachBeforeRangeRelease) {
  mapping_queue.Initialize(loom_runtime_device_transfer_queue(device));
  ASSERT_NO_FATAL_FAILURE(UseBacking(false, 3 * kSlabSize, &mapping_queue));
  const auto geometry = loom_runtime_pool_weight_geometry(storage_owner);
  IREE_ASSERT_OK(loom_runtime_memory_arena_allocate(pool, geometry,
                                                    3 * kSlabSize, &arena));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate_in_arena(
      arena, kSlabSize, 256, &statistics[0], &first));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate_in_arena(
      arena, kSlabSize, 256, &statistics[1], &second));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_commit(second, 0, kSlabSize));
  RoundTrip(loom_runtime_virtual_buffer_handle(second), 0, 0x12345678);
  mapping_queue.fail_next_map = true;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      loom_runtime_virtual_buffer_commit(first, 0, kSlabSize));
  EXPECT_EQ(statistics[0].committed_bytes, kSlabSize);
  EXPECT_EQ(statistics[1].committed_bytes, kSlabSize);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        loom_runtime_virtual_buffer_free(first));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        loom_runtime_virtual_buffer_free(second));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      loom_runtime_virtual_buffer_commit(second, 0, kSlabSize));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        loom_runtime_virtual_buffer_allocate_in_arena(
                            arena, kSlabSize, 256, &statistics[2], &third));
  // An optional consumer still observes the failed native mapping.
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        loom_runtime_virtual_buffer_try_allocate_in_arena(
                            arena, kSlabSize, 256, &statistics[2], &third));
  EXPECT_EQ(third, nullptr);
  // This injected failure rejected the edit before native mutation. The
  // peer's original content proves neither failed child cleanup detached it;
  // executing after an actual partial native failure is not a valid contract.
  CheckRetained(loom_runtime_virtual_buffer_handle(second), 0, 0x12345678);
  IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
  IREE_ASSERT_OK(loom_runtime_memory_arena_detach(arena));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_free(first));
  first = nullptr;
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_free(second));
  second = nullptr;
  EXPECT_EQ(statistics[0].committed_bytes, 0u);
  EXPECT_EQ(statistics[1].committed_bytes, 0u);
}

}  // namespace
