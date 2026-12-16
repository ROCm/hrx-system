// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/execution/workspace.h"

#include <array>
#include <memory>
#include <thread>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/runtime/device/device.h"
#include "loom/runtime/execution/execution.h"
#include "loom/runtime/execution/queues.h"

namespace {

TEST(WorkspaceLifetimeTest, NullLifetimeOperations) {
  loom_runtime_workspace_retain(nullptr);
  loom_runtime_workspace_release(nullptr);
}

class WorkspaceTest : public ::testing::TestWithParam<uint32_t> {
 protected:
  static constexpr iree_device_size_t kSlabBytes = 4096;

  struct loom_runtime_test_workspace_domain_t {
    // Owned timeline; queues may be shared with another independent timeline.
    loom_runtime_execution_t* execution = nullptr;
    // Caller-owned allocation view, released before joining consumers.
    iree_hal_buffer_t* buffer = nullptr;
    // Download destination kept alive through every accepted transfer.
    std::array<uint32_t, 16> output = {};
  };

  void SetUp() override {
    IREE_ASSERT_OK(loom_runtime_host_create(GetParam(), nullptr, nullptr,
                                            iree_allocator_system(), &host_));
    const loom_runtime_device_options_t options[] = {
        {
            .driver = loom_runtime_host_task_driver(host_),
            .uri = IREE_SV("task"),
            .name = IREE_SV("first"),
        },
        {
            .driver = loom_runtime_host_task_driver(host_),
            .uri = IREE_SV("task"),
            .name = IREE_SV("second"),
        }};
    IREE_ASSERT_OK(loom_runtime_device_group_allocate(
        host_, IREE_ARRAYSIZE(options), options, iree_allocator_system(),
        &group_));
    std::array<iree_hal_pool_family_access_t, 2> families = {};
    for (iree_host_size_t i = 0; i < families.size(); ++i) {
      auto* device = loom_runtime_device_group_at(group_, i);
      families[i] = {
          .family =
              iree_hal_queue_family(loom_runtime_device_dispatch_queue(device)),
          .usage =
              IREE_HAL_BUFFER_USAGE_STORAGE | IREE_HAL_BUFFER_USAGE_TRANSFER,
      };
      ASSERT_EQ(
          families[i].family,
          iree_hal_queue_family(loom_runtime_device_transfer_queue(device)));
      IREE_ASSERT_OK(loom_runtime_execution_queues_create(
          families[i].family, families[i].family, iree_allocator_system(),
          &execution_queues_[i]));
    }
    const iree_hal_pool_scope_t scope = {families.size(), families.data()};
    const iree_hal_slab_pool_options_t pool_options = {};
    auto* hal_group =
        loom_runtime_device_group(loom_runtime_device_group_at(group_, 0));
    IREE_ASSERT_OK(iree_hal_slab_pool_create(hal_group, scope, &pool_options,
                                             iree_allocator_system(),
                                             &backing_pool_));

    // This test's CPU queues have coherent access. Establish that through the
    // captured contract; sharing a group alone never licenses eliding barriers.
    iree_hal_memory_scope_t sites[2];
    for (iree_host_size_t i = 0; i < families.size(); ++i) {
      IREE_ASSERT_OK(iree_hal_device_group_resolve_memory_scope(
          hal_group, {IREE_HAL_MEMORY_SITE_QUEUE, families[i].family},
          &sites[i]));
    }
    iree_hal_memory_transition_pair_t pair;
    const auto table = iree_hal_pool_transition_table(backing_pool_);
    IREE_ASSERT_OK(iree_hal_memory_transition_prepare_pair(
        table, sites[0], sites[1], IREE_HAL_MEMORY_TRANSITION_ACQUIRE, &pair));
    const auto transition = iree_hal_memory_transition_query(table, pair);
    ASSERT_TRUE(iree_hal_memory_effects_is_empty(transition.release));
    ASSERT_TRUE(iree_hal_memory_effects_is_empty(transition.acquire));

    const iree_hal_asan_pool_options_t asan_options = {};
    IREE_ASSERT_OK(
        loom_runtime_workspace_create(hal_group, backing_pool_, &asan_options,
                                      iree_allocator_system(), &workspace_));
    // Only the workspace keeps the supplied source alive from this point on.
    iree_hal_pool_release(backing_pool_);
    backing_pool_ = nullptr;
    IREE_ASSERT_OK(loom_runtime_workspace_reserve(workspace_, kSlabBytes, 16));
    loom_runtime_test_workspace_domain_t* domains[] = {&producer_, &consumer_,
                                                       &independent_};
    for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(domains); ++i) {
      IREE_ASSERT_OK(loom_runtime_execution_create(
          execution_queues_[i % 2], workspace_, iree_allocator_system(),
          &domains[i]->execution));
    }
    IREE_ASSERT_OK(iree_hal_semaphore_create(
        loom_runtime_device_handle(loom_runtime_device_group_at(group_, 1)),
        IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0, IREE_HAL_SEMAPHORE_FLAG_DEFAULT,
        &gate_));
  }

  void TearDown() override {
    if (gate_) {
      // Open both consumer phases even if an assertion stopped the test.
      IREE_EXPECT_OK(iree_hal_semaphore_signal(gate_, 3, nullptr));
    }
    // An assertion may leave a caller view alive or miss queue_dealloca.
    // Release views before joining; accepted consumers still own their actual
    // borrows.
    for (auto* domain : {&producer_, &consumer_, &independent_}) {
      iree_hal_buffer_release(domain->buffer);
      domain->buffer = nullptr;
    }
    for (auto* domain : {&producer_, &consumer_, &independent_}) {
      if (domain->execution) {
        IREE_EXPECT_OK(loom_runtime_execution_drain(domain->execution));
        loom_runtime_execution_release(domain->execution);
      }
    }
    for (auto* queues : execution_queues_) {
      loom_runtime_execution_queues_release(queues);
    }
    iree_hal_semaphore_release(gate_);
    loom_runtime_workspace_release(workspace_);
    iree_hal_pool_release(backing_pool_);
    IREE_EXPECT_OK(loom_runtime_device_group_free(group_));
    loom_runtime_host_release(host_);
  }

  iree_status_t Allocate(loom_runtime_test_workspace_domain_t& domain) {
    const auto request =
        iree_hal_make_pool_reservation_request(sizeof(domain.output), 16);
    return loom_runtime_execution_alloca(domain.execution, 1, &request,
                                         &domain.buffer);
  }

  iree_status_t DownloadAndRelease(
      loom_runtime_test_workspace_domain_t& domain) {
    const iree_hal_transfer_region_t download_region = {
        .row_length = sizeof(domain.output),
        .row_count = 1,
        .slice_count = 1,
    };
    const iree_hal_transfer_operation_t download = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
        .download =
            {
                .source_buffer = domain.buffer,
                .target = domain.output.data(),
                .region = &download_region,
            },
    };
    uint64_t value = 0;
    IREE_RETURN_IF_ERROR(loom_runtime_execution_feedback(domain.execution, 1,
                                                         &download, &value));
    auto frontier = loom_runtime_execution_frontier(domain.execution);
    IREE_RETURN_IF_ERROR(loom_runtime_execution_barrier(
        domain.execution, {1, &frontier.semaphores[1], &frontier.values[1]}));
    IREE_RETURN_IF_ERROR(loom_runtime_execution_dealloca(
        domain.execution, domain.buffer, &value));
    iree_hal_buffer_release(domain.buffer);
    domain.buffer = nullptr;
    return iree_ok_status();
  }

  iree_status_t CompleteIndependentWork() {
    IREE_RETURN_IF_ERROR(Allocate(independent_));
    const uint32_t pattern = 0x13579BDF;
    const iree_hal_fill_region_t fill_region = {
        .row_length = sizeof(independent_.output),
        .row_count = 1,
        .slice_count = 1,
    };
    const iree_hal_transfer_operation_t fill = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_FILL,
        .fill =
            {
                .target_buffer = independent_.buffer,
                .region = &fill_region,
                .pattern = &pattern,
                .pattern_length = sizeof(pattern),
            },
    };
    uint64_t value = 0;
    IREE_RETURN_IF_ERROR(loom_runtime_execution_transfer(independent_.execution,
                                                         1, &fill, &value));
    IREE_RETURN_IF_ERROR(DownloadAndRelease(independent_));
    return loom_runtime_execution_drain(independent_.execution);
  }

  void Trim() {
    iree_device_size_t retained = 0;
    IREE_ASSERT_OK(loom_runtime_workspace_trim(workspace_, &retained));
  }

  static iree_status_t AllocateExecution(void* self,
                                         iree_allocator_command_t command,
                                         const void* parameters,
                                         void** inout_pointer) {
    auto* test = static_cast<WorkspaceTest*>(self);
    if (command != IREE_ALLOCATOR_COMMAND_FREE &&
        test->remaining_allocations_ != SIZE_MAX) {
      if (!test->remaining_allocations_) {
        return iree_status_from_code(IREE_STATUS_RESOURCE_EXHAUSTED);
      }
      --test->remaining_allocations_;
    }
    const auto allocator = iree_allocator_system();
    return allocator.ctl(allocator.self, command, parameters, inout_pointer);
  }

  // Owner-side execution/view allocations allowed before injected failure.
  size_t remaining_allocations_ = SIZE_MAX;
  // Application workers shared by both native CPU devices.
  loom_runtime_host_t* host_ = nullptr;
  // One topology/frontier namespace enclosing all pools and execution domains.
  loom_runtime_device_group_t* group_ = nullptr;
  // Owned only until its reference transfers to the shared workspace.
  iree_hal_pool_t* backing_pool_ = nullptr;
  // Separate device inventories sharing the same physical workspace scope.
  std::array<loom_runtime_execution_queues_t*, 2> execution_queues_ = {};
  // Shared geometry/accounting owner, independent of device records.
  loom_runtime_workspace_t* workspace_ = nullptr;
  // First-device producer of an escaping allocation.
  loom_runtime_test_workspace_domain_t producer_;
  // Second-device final consumer of the producer's allocation.
  loom_runtime_test_workspace_domain_t consumer_;
  // Independent first-device work using the same backing and worker budget.
  loom_runtime_test_workspace_domain_t independent_;
  // Test-controlled final reader readiness, opened before all teardown joins.
  iree_hal_semaphore_t* gate_ = nullptr;
  // Upload payload owned until all producer work has retired.
  std::array<uint32_t, 16> input_ = {};
};

TEST_P(WorkspaceTest, RejectedBatchPublishesNoPrefixOrTimelineEdge) {
  const iree_hal_pool_reservation_request_t requests[] = {
      iree_hal_make_pool_reservation_request(64, 16),
      iree_hal_make_pool_reservation_request(0, 16),
  };
  iree_hal_buffer_t* buffers[IREE_ARRAYSIZE(requests)] = {};
  const auto before = loom_runtime_execution_frontier(producer_.execution);
  const auto allocation_before =
      loom_runtime_execution_allocation_frontier(producer_.execution);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_runtime_execution_alloca(
          producer_.execution, IREE_ARRAYSIZE(requests), requests, buffers));
  for (auto* buffer : buffers) {
    EXPECT_EQ(buffer, nullptr);
    iree_hal_buffer_release(buffer);
  }
  const auto after = loom_runtime_execution_frontier(producer_.execution);
  EXPECT_EQ(after.values[0], before.values[0]);
  EXPECT_EQ(after.values[1], before.values[1]);
  const auto allocation_after =
      loom_runtime_execution_allocation_frontier(producer_.execution);
  EXPECT_EQ(allocation_after.values[0], allocation_before.values[0]);
  EXPECT_EQ(allocation_after.values[1], 0u);
  EXPECT_TRUE(loom_runtime_execution_is_retired(producer_.execution));
  EXPECT_EQ(loom_runtime_workspace_statistics(workspace_).reserve_count, 0u);
  IREE_ASSERT_OK(CompleteIndependentWork());
}

TEST_P(WorkspaceTest, AllocationReadinessDoesNotWaitForLaterWork) {
  IREE_ASSERT_OK(Allocate(producer_));
  const auto allocated =
      loom_runtime_execution_allocation_frontier(producer_.execution);
  const auto work = loom_runtime_execution_frontier(producer_.execution);
  EXPECT_EQ(allocated.semaphores[0], work.semaphores[0]);
  EXPECT_EQ(allocated.values[0], work.values[0]);
  EXPECT_EQ(allocated.values[1], 0u);

  uint64_t gate_value = 1;
  IREE_ASSERT_OK(loom_runtime_execution_barrier(producer_.execution,
                                                {1, &gate_, &gate_value}));
  const auto pending = loom_runtime_execution_frontier(producer_.execution);
  EXPECT_GT(pending.values[0], allocated.values[0]);
  const auto unchanged =
      loom_runtime_execution_allocation_frontier(producer_.execution);
  EXPECT_EQ(unchanged.values[0], allocated.values[0]);
  IREE_ASSERT_OK(
      loom_runtime_execution_wait(producer_.execution, allocated.values[0]));
  uint64_t completed = 0;
  IREE_ASSERT_OK(iree_hal_semaphore_query(pending.semaphores[0], &completed));
  EXPECT_LT(completed, pending.values[0]);
  IREE_ASSERT_OK(iree_hal_semaphore_signal(gate_, gate_value, nullptr));
  uint64_t released = 0;
  IREE_ASSERT_OK(loom_runtime_execution_dealloca(producer_.execution,
                                                 producer_.buffer, &released));
  iree_hal_buffer_release(producer_.buffer);
  producer_.buffer = nullptr;
  IREE_ASSERT_OK(Allocate(producer_));
  const auto next =
      loom_runtime_execution_allocation_frontier(producer_.execution);
  EXPECT_GT(next.values[0], pending.values[0]);
}

TEST_P(WorkspaceTest, BatchReusesInputWhileOutputRemainsLive) {
  const iree_hal_pool_reservation_request_t requests[] = {
      iree_hal_make_pool_reservation_request(kSlabBytes, 16),
      iree_hal_make_pool_reservation_request(kSlabBytes, 16),
  };
  const loom_runtime_workspace_plan_t plan = {
      .count = IREE_ARRAYSIZE(requests),
      .requests = requests,
      .output = &requests[1],
  };
  uint64_t private_bytes = 0, output_bytes = 0;
  IREE_ASSERT_OK(loom_runtime_workspace_prepare(workspace_, plan,
                                                &private_bytes, &output_bytes));
  EXPECT_EQ(private_bytes, kSlabBytes);
  EXPECT_EQ(output_bytes, kSlabBytes);
  iree_hal_buffer_t* buffers[IREE_ARRAYSIZE(requests)] = {};
  const auto before = loom_runtime_execution_frontier(producer_.execution);
  IREE_ASSERT_OK(loom_runtime_execution_alloca(
      producer_.execution, IREE_ARRAYSIZE(requests), requests, buffers));
  producer_.buffer = buffers[0];
  consumer_.buffer = buffers[1];
  const auto allocated = loom_runtime_execution_frontier(producer_.execution);
  EXPECT_EQ(allocated.values[0], before.values[0] + 1);
  EXPECT_EQ(allocated.values[1], before.values[1]);

  const uint32_t patterns[] = {0x12345678, 0x87654321, 0xabcdef01};
  iree_hal_transfer_operation_t fills[IREE_ARRAYSIZE(requests)] = {};
  iree_hal_fill_region_t fills_fill_regions[IREE_ARRAYSIZE(requests)] = {};
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(fills); ++i) {
    fills[i].type = IREE_HAL_TRANSFER_OPERATION_TYPE_FILL;
    fills[i].fill.target_buffer = buffers[i];
    fills_fill_regions[i] = {
        .row_length = requests[i].allocation_size,
        .row_count = 1,
        .slice_count = 1,
    };
    fills[i].fill.region = &fills_fill_regions[i];
    fills[i].fill.pattern = &patterns[i];
    fills[i].fill.pattern_length = sizeof(patterns[i]);
  }
  uint64_t completion = 0;
  IREE_ASSERT_OK(loom_runtime_execution_transfer(
      producer_.execution, IREE_ARRAYSIZE(fills), fills, &completion));
  IREE_ASSERT_OK(loom_runtime_execution_wait(producer_.execution, completion));
  const auto original = iree_hal_buffer_memory_view(producer_.buffer);
  EXPECT_EQ(original.backing,
            iree_hal_buffer_memory_view(consumer_.buffer).backing);
  EXPECT_EQ(loom_runtime_workspace_statistics(workspace_).bytes_committed,
            2 * kSlabBytes);

  // Acquisition is atomic, but input release is independent of the escaping
  // output. Submit reuse behind deallocation without a host wait in between.
  IREE_ASSERT_OK(loom_runtime_execution_dealloca(
      producer_.execution, producer_.buffer, &completion));
  iree_hal_buffer_release(producer_.buffer);
  producer_.buffer = nullptr;
  IREE_ASSERT_OK(loom_runtime_execution_alloca(producer_.execution, 1, requests,
                                               &producer_.buffer));
  fills[0].fill.target_buffer = producer_.buffer;
  fills[0].fill.pattern = &patterns[2];
  IREE_ASSERT_OK(loom_runtime_execution_transfer(producer_.execution, 1, fills,
                                                 &completion));
  IREE_ASSERT_OK(loom_runtime_execution_wait(producer_.execution, completion));
  const auto reused = iree_hal_buffer_memory_view(producer_.buffer);
  EXPECT_EQ(reused.backing, original.backing);
  EXPECT_EQ(reused.offset, original.offset);
  EXPECT_EQ(loom_runtime_workspace_statistics(workspace_).bytes_committed,
            2 * kSlabBytes);

  // The other device consumes output using the producer's actual dependency.
  auto produced = loom_runtime_execution_frontier(producer_.execution);
  IREE_ASSERT_OK(loom_runtime_execution_barrier(
      consumer_.execution, {1, &produced.semaphores[0], &produced.values[0]}));
  IREE_ASSERT_OK(DownloadAndRelease(producer_));
  IREE_ASSERT_OK(DownloadAndRelease(consumer_));
  IREE_ASSERT_OK(loom_runtime_execution_drain(producer_.execution));
  IREE_ASSERT_OK(loom_runtime_execution_drain(consumer_.execution));
  for (uint32_t value : producer_.output) {
    EXPECT_EQ(value, patterns[2]);
  }
  for (uint32_t value : consumer_.output) {
    EXPECT_EQ(value, patterns[1]);
  }
}

TEST_P(WorkspaceTest, FailedBatchViewKeepsAcceptedRootsUntilQueueRetirement) {
  loom_runtime_execution_release(producer_.execution);
  producer_.execution = nullptr;
  IREE_ASSERT_OK(loom_runtime_execution_create(execution_queues_[0], workspace_,
                                               {this, AllocateExecution},
                                               &producer_.execution));
  uint64_t gate_value = 1;
  IREE_ASSERT_OK(loom_runtime_execution_barrier(producer_.execution,
                                                {1, &gate_, &gate_value}));
  const iree_hal_pool_reservation_request_t requests[] = {
      iree_hal_make_pool_reservation_request(64, 16),
      iree_hal_make_pool_reservation_request(128, 16),
  };
  iree_hal_buffer_t* buffers[IREE_ARRAYSIZE(requests)] = {};
  const auto before = loom_runtime_execution_frontier(producer_.execution);
  // The first caller view succeeds; the second fails after HAL accepted both.
  remaining_allocations_ = 1;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      loom_runtime_execution_alloca(
          producer_.execution, IREE_ARRAYSIZE(requests), requests, buffers));
  remaining_allocations_ = SIZE_MAX;
  for (auto* buffer : buffers) {
    EXPECT_EQ(buffer, nullptr);
    iree_hal_buffer_release(buffer);
  }
  auto accepted = loom_runtime_execution_frontier(producer_.execution);
  EXPECT_EQ(accepted.values[0], before.values[0] + 1);
  EXPECT_EQ(
      loom_runtime_execution_allocation_frontier(producer_.execution).values[0],
      accepted.values[0]);
  EXPECT_TRUE(loom_runtime_execution_is_retired(producer_.execution));
  IREE_ASSERT_OK(loom_runtime_execution_barrier(
      consumer_.execution, {1, &accepted.semaphores[0], &accepted.values[0]}));
  loom_runtime_execution_release(producer_.execution);
  producer_.execution = nullptr;
  IREE_ASSERT_OK(CompleteIndependentWork());
  Trim();
  IREE_ASSERT_OK(iree_hal_semaphore_signal(gate_, 1, nullptr));
  IREE_ASSERT_OK(loom_runtime_execution_drain(consumer_.execution));
  Trim();
  const auto retired = loom_runtime_workspace_statistics(workspace_);
  EXPECT_EQ(retired.reservation_count, 0u);
  EXPECT_EQ(retired.bytes_committed, 0u);
  EXPECT_EQ(retired.reserve_count, 3u);
  EXPECT_EQ(retired.release_count, 3u);
}

TEST_P(WorkspaceTest, TrimReturnsUnusedSlabsAndPreservesLiveContents) {
  const auto request = iree_hal_make_pool_reservation_request(kSlabBytes, 16);
  for (auto* domain : {&producer_, &consumer_, &independent_}) {
    IREE_ASSERT_OK(loom_runtime_execution_alloca(domain->execution, 1, &request,
                                                 &domain->buffer));
    const auto frontier = loom_runtime_execution_frontier(domain->execution);
    IREE_ASSERT_OK(
        loom_runtime_execution_wait(domain->execution, frontier.values[0]));
  }
  const uint32_t pattern = 0x13579BDF;
  const iree_hal_fill_region_t fill_region = {
      .row_length = sizeof(producer_.output),
      .row_count = 1,
      .slice_count = 1,
  };
  const iree_hal_transfer_operation_t fill = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_FILL,
      .fill =
          {
              .target_buffer = producer_.buffer,
              .region = &fill_region,
              .pattern = &pattern,
              .pattern_length = sizeof(pattern),
          },
  };
  uint64_t value = 0;
  IREE_ASSERT_OK(
      loom_runtime_execution_transfer(producer_.execution, 1, &fill, &value));
  IREE_ASSERT_OK(loom_runtime_execution_wait(producer_.execution, value));

  for (auto* domain : {&consumer_, &independent_}) {
    IREE_ASSERT_OK(loom_runtime_execution_dealloca(domain->execution,
                                                   domain->buffer, &value));
    iree_hal_buffer_release(domain->buffer);
    domain->buffer = nullptr;
    IREE_ASSERT_OK(loom_runtime_execution_drain(domain->execution));
  }

  // Logical returns propagate through TLSF and the shared cache immediately.
  // The one live slab remains available with its contents unchanged; detached
  // native returns are no longer part of workspace retention accounting.
  iree_device_size_t retained_bytes = 0;
  IREE_ASSERT_OK(loom_runtime_workspace_trim(workspace_, &retained_bytes));
  EXPECT_EQ(retained_bytes, kSlabBytes);
  const auto retained = loom_runtime_workspace_statistics(workspace_);
  EXPECT_EQ(retained.reservation_count, 1u);
  EXPECT_EQ(retained.bytes_committed, kSlabBytes);
  IREE_ASSERT_OK(DownloadAndRelease(producer_));
  IREE_ASSERT_OK(loom_runtime_execution_drain(producer_.execution));
  for (uint32_t value : producer_.output) {
    EXPECT_EQ(value, pattern);
  }
  Trim();
  EXPECT_EQ(loom_runtime_workspace_statistics(workspace_).bytes_committed, 0u);
}

TEST_P(WorkspaceTest,
       IdleExpiryWaitsForRetirementAndDoesNotRefreshOnObservation) {
  const auto timeout = iree_make_duration_ms(3600000);
  EXPECT_FALSE(
      loom_runtime_workspace_trim_idle(workspace_, iree_time_now(), timeout));
  IREE_ASSERT_OK(Allocate(producer_));
  const auto allocated = loom_runtime_execution_frontier(producer_.execution);
  IREE_ASSERT_OK(
      loom_runtime_execution_wait(producer_.execution, allocated.values[0]));
  const auto distant = iree_time_now() + 2 * timeout;
  // A caller-owned view excludes expiry even after the model timeline retires.
  EXPECT_TRUE(loom_runtime_workspace_trim_idle(workspace_, distant, timeout));
  EXPECT_EQ(loom_runtime_workspace_statistics(workspace_).reservation_count,
            1u);
  const iree_hal_transfer_region_t upload_region = {
      .row_length = sizeof(input_),
      .row_count = 1,
      .slice_count = 1,
  };
  const iree_hal_transfer_operation_t upload = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
      .upload =
          {
              .source = input_.data(),
              .target_buffer = producer_.buffer,
              .region = &upload_region,
          },
  };
  uint64_t value = 0;
  IREE_ASSERT_OK(
      loom_runtime_execution_transfer(producer_.execution, 1, &upload, &value));
  IREE_ASSERT_OK(DownloadAndRelease(producer_));
  IREE_ASSERT_OK(loom_runtime_execution_drain(producer_.execution));
  // Final raw queue ownership can outlive semaphore readiness. Collection is
  // the production retirement predicate, not a delay or a larger timeout.
  while (loom_runtime_workspace_statistics(workspace_).reservation_count) {
    std::this_thread::yield();
  }
  const auto retired = iree_time_now();
  EXPECT_TRUE(loom_runtime_workspace_trim_idle(workspace_, retired, timeout));
  EXPECT_TRUE(loom_runtime_workspace_trim_idle(workspace_,
                                               retired + timeout / 2, timeout));
  EXPECT_GT(loom_runtime_workspace_statistics(workspace_).bytes_committed, 0u);
  // Expiry returns logical ownership without waiting for physical freeing.
  EXPECT_FALSE(
      loom_runtime_workspace_trim_idle(workspace_, retired + timeout, timeout));
  EXPECT_FALSE(loom_runtime_workspace_trim_idle(
      workspace_, retired + 2 * timeout, timeout));
  Trim();
  EXPECT_EQ(loom_runtime_workspace_statistics(workspace_).bytes_committed, 0u);
  IREE_ASSERT_OK(CompleteIndependentWork());
  for (uint32_t value : independent_.output) {
    EXPECT_EQ(value, 0x13579BDFu);
  }
}

TEST_P(WorkspaceTest, PersistentStateDoesNotKeepTransientWorkspaceActive) {
  const auto timeout = iree_make_duration_ms(3600000);
  const loom_runtime_pool_options_t pool_options = {};
  loom_runtime_pool_t* owner = nullptr;
  IREE_ASSERT_OK(loom_runtime_device_group_create_pool(
      group_, {IREE_SV("persistent"), 1}, &pool_options, &owner));
  auto* storage = loom_runtime_pool_storage(owner);
  const auto request =
      iree_hal_make_pool_reservation_request(sizeof(consumer_.output), 16);
  IREE_ASSERT_OK(loom_runtime_execution_alloca_from_pool(
      producer_.execution, storage, 1, &request, &consumer_.buffer));
  const auto allocated =
      loom_runtime_execution_allocation_frontier(producer_.execution);
  EXPECT_EQ(allocated.values[0],
            loom_runtime_execution_frontier(producer_.execution).values[0]);
  const uint32_t pattern = 0x2468ACE0;
  const iree_hal_fill_region_t fill_region = {
      .row_length = sizeof(consumer_.output),
      .row_count = 1,
      .slice_count = 1,
  };
  iree_hal_transfer_operation_t fill = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_FILL,
      .fill =
          {
              .target_buffer = consumer_.buffer,
              .region = &fill_region,
              .pattern = &pattern,
              .pattern_length = sizeof(pattern),
          },
  };
  uint64_t value = 0;
  IREE_ASSERT_OK(
      loom_runtime_execution_transfer(producer_.execution, 1, &fill, &value));
  IREE_ASSERT_OK(loom_runtime_execution_wait(producer_.execution, value));
  // Storage is live, but no command workspace has been acquired yet.
  EXPECT_LT(allocated.values[0], value);
  EXPECT_EQ(allocated.values[0],
            loom_runtime_execution_allocation_frontier(producer_.execution)
                .values[0]);
  EXPECT_FALSE(
      loom_runtime_workspace_trim_idle(workspace_, iree_time_now(), timeout));

  // Repeated transient allocations on the same execution must retire behind
  // independently retained model state without keeping their slabs hot.
  for (int iteration = 0; iteration < 4; ++iteration) {
    IREE_ASSERT_OK(Allocate(producer_));
    fill.fill.target_buffer = producer_.buffer;
    IREE_ASSERT_OK(
        loom_runtime_execution_transfer(producer_.execution, 1, &fill, &value));
    IREE_ASSERT_OK(DownloadAndRelease(producer_));
    IREE_ASSERT_OK(loom_runtime_execution_drain(producer_.execution));
    for (uint32_t actual : producer_.output) {
      EXPECT_EQ(actual, pattern);
    }
  }
  // Queue root retirement can trail semaphore readiness. Advance the idle
  // policy until it observes that actual boundary; the outer harness catches
  // a lost retirement, without a timing assumption in this witness.
  while (loom_runtime_workspace_trim_idle(
      workspace_, iree_time_now() + 2 * timeout, timeout)) {
    std::this_thread::yield();
  }
  EXPECT_EQ(loom_runtime_workspace_statistics(workspace_).bytes_committed, 0u);

  const iree_hal_transfer_region_t download_region = {
      .row_length = sizeof(consumer_.output),
      .row_count = 1,
      .slice_count = 1,
  };
  const iree_hal_transfer_operation_t download = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
      .download =
          {
              .source_buffer = consumer_.buffer,
              .target = consumer_.output.data(),
              .region = &download_region,
          },
  };
  IREE_ASSERT_OK(loom_runtime_execution_transfer(producer_.execution, 1,
                                                 &download, &value));
  IREE_ASSERT_OK(loom_runtime_execution_wait(producer_.execution, value));
  for (uint32_t actual : consumer_.output) {
    EXPECT_EQ(actual, pattern);
  }
  IREE_ASSERT_OK(loom_runtime_execution_dealloca(producer_.execution,
                                                 consumer_.buffer, &value));
  iree_hal_buffer_release(consumer_.buffer);
  consumer_.buffer = nullptr;
  IREE_ASSERT_OK(loom_runtime_execution_drain(producer_.execution));
  EXPECT_FALSE(
      loom_runtime_workspace_trim_idle(workspace_, iree_time_now(), timeout));
}

TEST_P(WorkspaceTest,
       SharedEscapeRetiresAfterLastReaderWithoutBlockingOtherWork) {
  // Establish both reservations in one slab before holding the last reader.
  // Submission alone can leave native backing acquisition pending.
  for (auto* domain : {&producer_, &consumer_}) {
    IREE_ASSERT_OK(Allocate(*domain));
    const auto frontier = loom_runtime_execution_frontier(domain->execution);
    IREE_ASSERT_OK(
        loom_runtime_execution_wait(domain->execution, frontier.values[0]));
  }
  for (size_t i = 0; i < input_.size(); ++i) {
    input_[i] = 17 + i * i;
  }
  const iree_hal_transfer_region_t upload_region = {
      .row_length = sizeof(input_),
      .row_count = 1,
      .slice_count = 1,
  };
  const iree_hal_transfer_operation_t upload = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
      .upload =
          {
              .source = input_.data(),
              .target_buffer = producer_.buffer,
              .region = &upload_region,
          },
  };
  uint64_t value = 0;
  IREE_ASSERT_OK(
      loom_runtime_execution_transfer(producer_.execution, 1, &upload, &value));
  const auto produced = loom_runtime_execution_frontier(producer_.execution);
  iree_hal_semaphore_t* waits[] = {produced.semaphores[0], gate_};
  uint64_t wait_values[] = {produced.values[0], 1};
  IREE_ASSERT_OK(loom_runtime_execution_barrier(consumer_.execution,
                                                {2, waits, wait_values}));
  const iree_hal_transfer_region_t copy_region = {
      .row_length = sizeof(input_),
      .row_count = 1,
      .slice_count = 1,
  };
  const iree_hal_transfer_operation_t copy = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_COPY,
      .copy =
          {
              .source_buffer = producer_.buffer,
              .target_buffer = consumer_.buffer,
              .region = &copy_region,
          },
  };
  IREE_ASSERT_OK(
      loom_runtime_execution_transfer(consumer_.execution, 1, &copy, &value));
  auto consumed = loom_runtime_execution_frontier(consumer_.execution);
  // The allocation owner explicitly joins the other domain's last read.
  // No queue order, shared pool, or device-group membership supplies this edge.
  IREE_ASSERT_OK(loom_runtime_execution_barrier(
      producer_.execution, {1, &consumed.semaphores[0], &consumed.values[0]}));
  IREE_ASSERT_OK(loom_runtime_execution_dealloca(producer_.execution,
                                                 producer_.buffer, &value));
  iree_hal_buffer_release(producer_.buffer);
  producer_.buffer = nullptr;
  IREE_ASSERT_OK(DownloadAndRelease(consumer_));

  IREE_ASSERT_OK(CompleteIndependentWork());
  for (uint32_t actual : independent_.output) {
    EXPECT_EQ(actual, 0x13579BDFu);
  }
  uint64_t observed = 0;
  IREE_ASSERT_OK(iree_hal_semaphore_query(consumed.semaphores[0], &observed));
  EXPECT_LT(observed, consumed.values[0]);
  EXPECT_FALSE(loom_runtime_execution_is_retired(producer_.execution));
  Trim();
  const auto live = loom_runtime_workspace_statistics(workspace_);
  EXPECT_EQ(live.reservation_count, 2u);
  EXPECT_EQ(live.slab_count, 1u);
  EXPECT_EQ(live.bytes_committed, kSlabBytes);

  IREE_ASSERT_OK(iree_hal_semaphore_signal(gate_, 1, nullptr));
  IREE_ASSERT_OK(loom_runtime_execution_drain(consumer_.execution));
  IREE_ASSERT_OK(loom_runtime_execution_drain(producer_.execution));
  EXPECT_EQ(consumer_.output, input_);
  EXPECT_TRUE(loom_runtime_execution_is_retired(producer_.execution));
  Trim();
  const auto retired = loom_runtime_workspace_statistics(workspace_);
  EXPECT_EQ(retired.reservation_count, 0u);
  EXPECT_EQ(retired.bytes_committed, 0u);
  EXPECT_EQ(retired.reserve_count, 3u);
  EXPECT_EQ(retired.release_count, 3u);
}

TEST_P(WorkspaceTest, ReleasedExecutionPreservesPendingRawAllocationOwnership) {
  uint64_t gate_value = 1;
  IREE_ASSERT_OK(loom_runtime_execution_barrier(producer_.execution,
                                                {1, &gate_, &gate_value}));
  const iree_hal_pool_reservation_request_t requests[] = {
      iree_hal_make_pool_reservation_request(64, 16),
      iree_hal_make_pool_reservation_request(128, 16),
  };
  iree_hal_buffer_t* buffers[IREE_ARRAYSIZE(requests)] = {};
  IREE_ASSERT_OK(loom_runtime_execution_alloca(
      producer_.execution, IREE_ARRAYSIZE(requests), requests, buffers));
  uint64_t value = 0;
  iree_status_t status = iree_ok_status();
  for (auto* buffer : buffers) {
    if (iree_status_is_ok(status)) {
      status =
          loom_runtime_execution_dealloca(producer_.execution, buffer, &value);
    }
    iree_hal_buffer_release(buffer);
  }
  IREE_ASSERT_OK(status);
  EXPECT_TRUE(loom_runtime_execution_is_retired(producer_.execution));
  auto pending = loom_runtime_execution_frontier(producer_.execution);
  IREE_ASSERT_OK(loom_runtime_execution_barrier(
      consumer_.execution, {1, &pending.semaphores[0], &pending.values[0]}));
  loom_runtime_execution_release(producer_.execution);
  producer_.execution = nullptr;

  // Accepted raw allocation records survive their model. Releasing that model
  // must not join the held queue or reclaim backing still borrowed by HAL.
  IREE_ASSERT_OK(CompleteIndependentWork());
  for (uint32_t actual : independent_.output) {
    EXPECT_EQ(actual, 0x13579BDFu);
  }
  auto joined = loom_runtime_execution_frontier(consumer_.execution);
  uint64_t observed = 0;
  IREE_ASSERT_OK(iree_hal_semaphore_query(joined.semaphores[0], &observed));
  EXPECT_LT(observed, joined.values[0]);
  Trim();
  // The CPU alloca waits before reserving physical storage. Its pending buffer
  // still borrows the pool even though only independent work has allocated.
  const auto held = loom_runtime_workspace_statistics(workspace_);
  EXPECT_EQ(held.reservation_count, 0u);
  EXPECT_EQ(held.reserve_count, 1u);
  IREE_ASSERT_OK(iree_hal_semaphore_signal(gate_, 1, nullptr));
  IREE_ASSERT_OK(loom_runtime_execution_drain(consumer_.execution));
  Trim();
  const auto retired = loom_runtime_workspace_statistics(workspace_);
  EXPECT_EQ(retired.reservation_count, 0u);
  EXPECT_EQ(retired.bytes_committed, 0u);
  EXPECT_EQ(retired.reserve_count, 3u);
  EXPECT_EQ(retired.release_count, 3u);
}

TEST_P(WorkspaceTest, LiveEscapeDoesNotRetainRetiredGeneration) {
  IREE_ASSERT_OK(Allocate(producer_));
  const uint32_t pattern = 0x2468ACE0;
  const iree_hal_fill_region_t fill_region = {
      .row_length = sizeof(producer_.output),
      .row_count = 1,
      .slice_count = 1,
  };
  const iree_hal_transfer_operation_t fill = {
      .type = IREE_HAL_TRANSFER_OPERATION_TYPE_FILL,
      .fill =
          {
              .target_buffer = producer_.buffer,
              .region = &fill_region,
              .pattern = &pattern,
              .pattern_length = sizeof(pattern),
          },
  };
  uint64_t value = 0;
  IREE_ASSERT_OK(
      loom_runtime_execution_transfer(producer_.execution, 1, &fill, &value));

  // A model's escaping input/output is allocated before its private command
  // transients. Geometry may grow while that escape remains live.
  IREE_ASSERT_OK(
      loom_runtime_workspace_reserve(workspace_, 2 * kSlabBytes, 16));
  const auto request = iree_hal_make_pool_reservation_request(64, 16);
  iree_hal_buffer_t* buffer = nullptr;
  IREE_ASSERT_OK(
      loom_runtime_execution_alloca(producer_.execution, 1, &request, &buffer));
  std::unique_ptr<iree_hal_buffer_t, decltype(&iree_hal_buffer_release)>
      transient(buffer, &iree_hal_buffer_release);
  IREE_ASSERT_OK(loom_runtime_execution_dealloca(producer_.execution,
                                                 transient.get(), &value));
  transient.reset();
  IREE_ASSERT_OK(loom_runtime_execution_wait(producer_.execution, value));

  // Moving to a third geometry makes the middle generation entirely idle.
  // Its raw captures must retire independently of the earlier live escape.
  IREE_ASSERT_OK(
      loom_runtime_workspace_reserve(workspace_, 4 * kSlabBytes, 16));
  IREE_ASSERT_OK(CompleteIndependentWork());
  const auto live = loom_runtime_workspace_statistics(workspace_);
  EXPECT_EQ(live.reservation_count, 1u);
  EXPECT_EQ(live.slab_count, 2u);
  EXPECT_EQ(live.bytes_committed, 5 * kSlabBytes);

  IREE_ASSERT_OK(DownloadAndRelease(producer_));
  IREE_ASSERT_OK(loom_runtime_execution_drain(producer_.execution));
  for (uint32_t actual : producer_.output) {
    EXPECT_EQ(actual, pattern);
  }
  Trim();
  const auto retired = loom_runtime_workspace_statistics(workspace_);
  EXPECT_EQ(retired.reservation_count, 0u);
  EXPECT_EQ(retired.bytes_committed, 0u);
  EXPECT_EQ(retired.reserve_count, 3u);
  EXPECT_EQ(retired.release_count, 3u);
}

TEST_P(WorkspaceTest, OutputLifetimeDoesNotPinIndependentWorkspace) {
  constexpr iree_device_size_t kOutputBytes = 64;
  constexpr iree_device_size_t kWorkspaceBytes = 3072;
  for (bool combined : {true, false}) {
    const uint64_t gate_value = combined ? 1 : 2;
    const iree_hal_pool_reservation_request_t requests[] = {
        iree_hal_make_pool_reservation_request(
            combined ? kOutputBytes + kWorkspaceBytes : kOutputBytes, 16),
        iree_hal_make_pool_reservation_request(kWorkspaceBytes, 16),
    };
    iree_hal_buffer_t* buffers[2] = {};
    IREE_ASSERT_OK(loom_runtime_execution_alloca(
        producer_.execution, combined ? 1 : 2, requests, buffers));
    producer_.buffer = buffers[0];
    std::unique_ptr<iree_hal_buffer_t, decltype(&iree_hal_buffer_release)>
        workspace(buffers[1], &iree_hal_buffer_release);
    const uint32_t pattern = 0x2468ACE0;
    const iree_hal_fill_region_t fill_region = {
        .row_length = kOutputBytes,
        .row_count = 1,
        .slice_count = 1,
    };
    const iree_hal_transfer_operation_t fill = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_FILL,
        .fill =
            {
                .target_buffer = producer_.buffer,
                .region = &fill_region,
                .pattern = &pattern,
                .pattern_length = sizeof(pattern),
            },
    };
    uint64_t value = 0;
    IREE_ASSERT_OK(
        loom_runtime_execution_transfer(producer_.execution, 1, &fill, &value));
    const auto produced = loom_runtime_execution_frontier(producer_.execution);
    iree_hal_semaphore_t* waits[] = {produced.semaphores[0], gate_};
    uint64_t wait_values[] = {produced.values[0], gate_value};
    IREE_ASSERT_OK(loom_runtime_execution_barrier(consumer_.execution,
                                                  {2, waits, wait_values}));
    const iree_hal_transfer_region_t download_region = {
        .row_length = kOutputBytes,
        .row_count = 1,
        .slice_count = 1,
    };
    const iree_hal_transfer_operation_t download = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
        .download =
            {
                .source_buffer = producer_.buffer,
                .target = consumer_.output.data(),
                .region = &download_region,
            },
    };
    uint64_t consumed = 0;
    IREE_ASSERT_OK(loom_runtime_execution_transfer(consumer_.execution, 1,
                                                   &download, &consumed));
    if (workspace) {
      IREE_ASSERT_OK(loom_runtime_execution_dealloca(producer_.execution,
                                                     workspace.get(), &value));
      workspace.reset();
    }
    iree_hal_buffer_release(producer_.buffer);
    producer_.buffer = nullptr;
    IREE_ASSERT_OK(loom_runtime_execution_wait(producer_.execution, value));
    auto retained = loom_runtime_workspace_statistics(workspace_);
    EXPECT_EQ(retained.bytes_reserved,
              combined ? kOutputBytes + kWorkspaceBytes : kOutputBytes);
    EXPECT_EQ(retained.bytes_committed, kSlabBytes);

    // A held output must not prevent another operation using the generation
    // storage. A combined root instead forces a second backing range.
    IREE_ASSERT_OK(loom_runtime_execution_alloca(
        independent_.execution, 1, &requests[1], &independent_.buffer));
    const auto allocated =
        loom_runtime_execution_frontier(independent_.execution);
    IREE_ASSERT_OK(loom_runtime_execution_wait(independent_.execution,
                                               allocated.values[0]));
    EXPECT_EQ(loom_runtime_workspace_statistics(workspace_).bytes_committed,
              (combined ? 2 : 1) * kSlabBytes);
    const uint32_t workspace_pattern = 0x13579BDF;
    const iree_hal_fill_region_t overwrite_region = {
        .row_length = kWorkspaceBytes,
        .row_count = 1,
        .slice_count = 1,
    };
    const iree_hal_transfer_operation_t overwrite = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_FILL,
        .fill =
            {
                .target_buffer = independent_.buffer,
                .region = &overwrite_region,
                .pattern = &workspace_pattern,
                .pattern_length = sizeof(workspace_pattern),
            },
    };
    IREE_ASSERT_OK(loom_runtime_execution_transfer(independent_.execution, 1,
                                                   &overwrite, &value));
    IREE_ASSERT_OK(DownloadAndRelease(independent_));
    IREE_ASSERT_OK(loom_runtime_execution_drain(independent_.execution));
    for (uint32_t actual : independent_.output) {
      EXPECT_EQ(actual, workspace_pattern);
    }
    const auto consumer = loom_runtime_execution_frontier(consumer_.execution);
    uint64_t observed = 0;
    IREE_ASSERT_OK(iree_hal_semaphore_query(consumer.semaphores[0], &observed));
    EXPECT_LT(observed, consumed);
    IREE_ASSERT_OK(iree_hal_semaphore_signal(gate_, gate_value, nullptr));
    IREE_ASSERT_OK(loom_runtime_execution_drain(consumer_.execution));
    IREE_ASSERT_OK(loom_runtime_execution_drain(producer_.execution));
    for (uint32_t actual : consumer_.output) {
      EXPECT_EQ(actual, pattern);
    }
    Trim();
    EXPECT_EQ(loom_runtime_workspace_statistics(workspace_).bytes_committed,
              0u);
  }
}

TEST_P(WorkspaceTest, CaptureCompactionPreservesLiveRootsAcrossRingWrap) {
  // Retire a prefix so the following full-ring compaction wraps physically.
  IREE_ASSERT_OK(Allocate(producer_));
  uint64_t value = 0;
  IREE_ASSERT_OK(loom_runtime_execution_dealloca(producer_.execution,
                                                 producer_.buffer, &value));
  iree_hal_buffer_release(producer_.buffer);
  producer_.buffer = nullptr;
  IREE_ASSERT_OK(loom_runtime_execution_wait(producer_.execution, value));
  IREE_ASSERT_OK(Allocate(producer_));

  // Interleave long-lived values with retired command-private allocations on
  // the same execution. The oldest live root cannot hide the completed ones.
  using Buffer =
      std::unique_ptr<iree_hal_buffer_t, decltype(&iree_hal_buffer_release)>;
  std::vector<Buffer> buffers;
  const auto request = iree_hal_make_pool_reservation_request(64, 16);
  for (uint32_t i = 0; i < 32; ++i) {
    iree_hal_buffer_t* buffer = nullptr;
    IREE_ASSERT_OK(loom_runtime_execution_alloca(producer_.execution, 1,
                                                 &request, &buffer));
    buffers.emplace_back(buffer, &iree_hal_buffer_release);
    const uint32_t pattern = i + 1;
    const iree_hal_fill_region_t fill_region = {
        .row_length = 64,
        .row_count = 1,
        .slice_count = 1,
    };
    const iree_hal_transfer_operation_t fill = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_FILL,
        .fill =
            {
                .target_buffer = buffer,
                .region = &fill_region,
                .pattern = &pattern,
                .pattern_length = sizeof(pattern),
            },
    };
    IREE_ASSERT_OK(
        loom_runtime_execution_transfer(producer_.execution, 1, &fill, &value));
    if (!(i % 2)) {
      IREE_ASSERT_OK(
          loom_runtime_execution_dealloca(producer_.execution, buffer, &value));
      buffers.back().reset();
    }
    IREE_ASSERT_OK(loom_runtime_execution_wait(producer_.execution, value));
  }
  EXPECT_EQ(loom_runtime_workspace_statistics(workspace_).reservation_count,
            17u);
  for (size_t i = 1; i < buffers.size(); i += 2) {
    const iree_hal_transfer_region_t download_region = {
        .row_length = sizeof(uint32_t),
        .row_count = 1,
        .slice_count = 1,
    };
    const iree_hal_transfer_operation_t download = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
        .download =
            {
                .source_buffer = buffers[i].get(),
                .target = &consumer_.output[i / 2],
                .region = &download_region,
            },
    };
    IREE_ASSERT_OK(loom_runtime_execution_transfer(producer_.execution, 1,
                                                   &download, &value));
    IREE_ASSERT_OK(loom_runtime_execution_dealloca(producer_.execution,
                                                   buffers[i].get(), &value));
    buffers[i].reset();
  }
  IREE_ASSERT_OK(loom_runtime_execution_dealloca(producer_.execution,
                                                 producer_.buffer, &value));
  iree_hal_buffer_release(producer_.buffer);
  producer_.buffer = nullptr;
  IREE_ASSERT_OK(loom_runtime_execution_drain(producer_.execution));
  for (size_t i = 0; i < consumer_.output.size(); ++i) {
    EXPECT_EQ(consumer_.output[i], 2 * (i + 1));
  }
  Trim();
  const auto retired = loom_runtime_workspace_statistics(workspace_);
  EXPECT_EQ(retired.reservation_count, 0u);
  EXPECT_EQ(retired.bytes_committed, 0u);
  EXPECT_EQ(retired.reserve_count, 34u);
  EXPECT_EQ(retired.release_count, 34u);
}

INSTANTIATE_TEST_SUITE_P(Workers, WorkspaceTest, ::testing::Values(1, 4));

}  // namespace
