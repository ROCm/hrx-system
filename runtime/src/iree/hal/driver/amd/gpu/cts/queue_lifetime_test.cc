// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <array>
#include <memory>
#include <semaphore>
#include <thread>
#include <vector>

#include "iree/hal/cts/util/test_base.h"
#include "iree/hal/driver/amd/gpu/cts/test_device.h"
#include "iree/hal/driver/amd/gpu/queue/aql/queue.h"
#include "iree/hal/driver/amd/gpu/queue/pm4/queue.h"
#include "iree/hal/driver/amd/gpu/queue/semaphore.h"
#include "iree/hal/driver/amd/gpu/queue/signal.h"
#include "iree/hal/slab_pool.h"
#include "iree/testing/status_matchers.h"

namespace iree::hal::amd::gpu::cts {
namespace {

using iree::hal::cts::Ref;

// Holds one exact host allocation while every other allocation continues to
// the system allocator. Only the allocator dependency is controlled here.
class HostAllocationGate {
 public:
  static constexpr size_t kNext = SIZE_MAX;

  iree_allocator_t allocator() {
    return {this, [](void* self, iree_allocator_command_t command,
                     const void* params, void** inout_pointer) {
              auto* gate = static_cast<HostAllocationGate*>(self);
              bool held = false;
              if (command != IREE_ALLOCATOR_COMMAND_FREE) {
                size_t size =
                    static_cast<const iree_allocator_alloc_params_t*>(params)
                        ->byte_length;
                size_t expected = gate->size_.load();
                held = expected && (expected == kNext || expected == size) &&
                       gate->size_.compare_exchange_strong(expected, 0);
                if (held) {
                  gate->allocation_thread = std::this_thread::get_id();
                  gate->entered_.release();
                  gate->resume_.acquire();
                }
              }
              const auto system = iree_allocator_system();
              auto status =
                  held && gate->fail_
                      ? iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                         "host allocation unavailable")
                      : system.ctl(system.self, command, params, inout_pointer);
              if (held) {
                gate->returned_.release();
              }
              return status;
            }};
  }

  class Hold {
   public:
    Hold(HostAllocationGate* gate, size_t size, bool fail) : gate_(gate) {
      gate_->fail_ = fail;
      gate_->size_ = size;
    }
    ~Hold() {
      if (!gate_->size_.exchange(0)) {
        gate_->resume_.release();
        gate_->returned_.acquire();
      }
    }
    void WaitEntered() { gate_->entered_.acquire(); }

   private:
    // Gate outliving the allocation and its caller's queue-construction join.
    HostAllocationGate* gate_;
  };

  // Read only after the allocation-entry semaphore publishes this value.
  std::thread::id allocation_thread;

 private:
  // Zero when disarmed; otherwise an exact size or kNext for any allocation.
  std::atomic<size_t> size_{0};
  // Hold policy, published before the constructor thread enters the allocator.
  bool fail_ = false;
  // Publishes entry before the system allocator call.
  std::binary_semaphore entered_{0};
  // Releases the held caller after independent device output is observed.
  std::binary_semaphore resume_{0};
  // Joins the final allocator callback access before gate destruction.
  std::binary_semaphore returned_{0};
};

class GpuNativeQueueLifetimeTest
    : public GpuNativeTest,
      public ::testing::WithParamInterface<amdf_queue_command_type_t> {
 protected:
  amdf_queue_command_type_t command_type() const override { return GetParam(); }

  void SetUp() override {
    allocator_.backing = host_allocation_gate_.allocator();
    IREE_ASSERT_OK(memory_gate_.CreateFabric(&fabric_));
    GpuNativeTest::SetUp();
    if (HasFatalFailure() || IsSkipped()) {
      return;
    }
    // Five live compute queues cover the provisioned lane, the fixture lane,
    // two existing dynamic lanes, and one concurrent constructor. Tests that
    // release at this limit observe asynchronous capacity return without
    // accidentally allocating a different persistent coordinate.
    options_.maximum_queue_count = 5;
    domain_ = context_;
    Create();
    if (HasFatalFailure()) {
      return;
    }
    const iree_hal_pool_family_access_t access = {
        .family = iree_hal_queue_family(queues_[0]),
        .usage = IREE_HAL_BUFFER_USAGE_TRANSFER,
        .interfaces = UINT64_C(1) << IREE_HAL_BUFFER_INTERFACE_DEVICE_ADDRESS,
    };
    const iree_hal_pool_scope_t scope = {
        .family_count = 1,
        .families = &access,
    };
    iree_hal_slab_pool_options_t options;
    iree_hal_slab_pool_options_initialize(&options);
    IREE_ASSERT_OK(iree_hal_slab_pool_create(group_, scope, &options,
                                             iree_allocator_system(), &pool_));
  }

  void TearDown() override {
    iree_hal_pool_release(pool_);
    GpuNativeTest::TearDown();
  }

  void FrontierAllocationProgress(bool fail);
  void AllocationReleaseProgress(size_t allocation_size, bool fail);
  void MembershipProgress(iree_hal_queue_t* saturated_queue,
                          uint32_t acquired_count);

  iree_status_t AcquireQueueWhenCapacityReturns(iree_hal_queue_t** out_queue) {
    iree_hal_queue_params_t params;
    iree_hal_queue_params_initialize(&params);
    return iree_hal_queue_acquire_with_flags(
        iree_hal_queue_family(queues_[0]), &params,
        IREE_HAL_QUEUE_ACQUIRE_FLAG_WAIT_FOR_RETIRING_CAPACITY, out_queue);
  }

  // Native dependency gate, joined by base teardown before its table expires.
  NativeMemoryGate memory_gate_;
  // Host allocator dependency, alive through the base's device teardown.
  HostAllocationGate host_allocation_gate_;
  // Explicit physical backing for recording and independent allocation work.
  iree_hal_pool_t* pool_ = nullptr;
  // Device's stable native signal domain, borrowed through device teardown.
  const void* domain_ = nullptr;
};

void GpuNativeQueueLifetimeTest::MembershipProgress(
    iree_hal_queue_t* saturated_queue, uint32_t acquired_count) {
  Ref<iree_hal_semaphore_t> progress, done;
  CreateSemaphore(progress.out());
  CreateSemaphore(done.out());
  iree_hal_semaphore_t* progress_handle = progress;
  iree_hal_semaphore_t* done_handle = done;
  Ref<iree_hal_buffer_t> output;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool_, iree_hal_make_pool_reservation_request(256, 4),
      iree_infinite_timeout(), output.out()));
  std::vector<Ref<iree_hal_queue_t>> acquired(acquired_count);
  // Retain the first completion callback so no native retirement credit can
  // return, even though the GPU continues executing accepted work.
  CompletionPause pause{
      reinterpret_cast<iree_async_semaphore_t*>(progress_handle)};
  uint64_t previous = 1;
  IREE_ASSERT_OK(pause.Arm(previous));
  IREE_ASSERT_OK(iree_hal_queue_barrier(
      saturated_queue, {}, {1, &progress_handle, &previous}, nullptr, 0));
  pause.entered.acquire();
  for (uint32_t i = 0; i <= options_.queue.retirement_capacity; ++i) {
    uint64_t next = previous + 1;
    IREE_ASSERT_OK(iree_hal_queue_barrier(
        saturated_queue, {1, &progress_handle, &previous},
        {1, &progress_handle, &next}, nullptr, 0));
    previous = next;
  }
  // Coordinate expansion must pass native-capacity waiters. The caller owns
  // the prerequisite that will let those waiters retire after acquisition.
  for (auto& queue : acquired) {
    IREE_ASSERT_OK(AcquireQueue(queue.out()));
  }
  const uint32_t pattern = 0x1234CAFE;
  uint64_t one = 1;
  IREE_ASSERT_OK(iree_hal_queue_fill_linear(
      acquired.back(), {1, &progress_handle, &previous},
      {1, &done_handle, &one}, output, 0, 256, &pattern, sizeof(pattern),
      nullptr, 0));
  pause.Join();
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
              .source_buffer = output,
              .target = observed.data(),
              .region = &download_region,
          },
  };
  uint64_t two = 2;
  IREE_ASSERT_OK(iree_hal_queue_transfer(queues_[1], {1, &done_handle, &one},
                                         {1, &done_handle, &two}, 1, &download,
                                         nullptr));
  IREE_ASSERT_OK(
      iree_hal_semaphore_wait(done, two, iree_infinite_timeout(), 0));
  for (uint32_t value : observed) {
    EXPECT_EQ(value, pattern);
  }
}

TEST_P(GpuNativeQueueLifetimeTest,
       AcquisitionProgressesPastFullComputeSubmissionWindow) {
  // The third coordinate expands the two provisioned queues' metadata.
  MembershipProgress(queues_[0], 1);
}

TEST_P(GpuNativeQueueLifetimeTest,
       AcquisitionProgressesPastFullTransferSubmissionWindow) {
  const auto* specs =
      iree_hal_device_spec_queues(iree_hal_device_spec(device_));
  const iree_hal_queue_family_t* transfer_family = nullptr;
  for (uint32_t i = 0; i < specs->family_count; ++i) {
    const auto roles = specs->families[i].role_flags;
    if ((roles & IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_TRANSFER) &&
        !(roles & IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_DISPATCH)) {
      transfer_family = iree_hal_device_queue_family(device_, i);
      break;
    }
  }
  if (!transfer_family) {
    GTEST_SKIP() << "Native SDMA family is unavailable";
  }
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  Ref<iree_hal_queue_t> transfer;
  IREE_ASSERT_OK(
      iree_hal_queue_acquire(transfer_family, &params, transfer.out()));
  // SDMA owns the third coordinate. Keep two more queues live to force the
  // next expansion, from four coordinates to eight.
  MembershipProgress(transfer, 2);
}

void GpuNativeQueueLifetimeTest::FrontierAllocationProgress(bool fail) {
  Ref<iree_hal_buffer_t> output;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool_, iree_hal_make_pool_reservation_request(256, 4),
      iree_infinite_timeout(), output.out()));
  Ref<iree_hal_semaphore_t> start, filled, done;
  CreateSemaphore(start.out());
  CreateSemaphore(filled.out());
  CreateSemaphore(done.out());
  iree_hal_semaphore_t* start_handle = start;
  iree_hal_semaphore_t* filled_handle = filled;
  iree_hal_semaphore_t* done_handle = done;
  uint64_t one = 1;
  const uint32_t pattern = 0x1234CAFE;
  Ref<iree_hal_queue_t> acquired;
  std::jthread constructor;
  {
    // Two provisioned coordinates expand to four when a third is acquired.
    // Select the real signal-table allocation, after vector installation.
    const size_t table_size =
        sizeof(iree_hal_amd_gpu_signal_frontiers_t) +
        options_.queue.retirement_capacity * 4 * sizeof(uint64_t);
    HostAllocationGate::Hold hold(&host_allocation_gate_, table_size, fail);
    constructor = std::jthread([&] {
      auto status = AcquireQueue(acquired.out());
      if (fail) {
        IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, status);
      } else {
        IREE_EXPECT_OK(status);
      }
    });
    hold.WaitEntered();
    EXPECT_EQ(host_allocation_gate_.allocation_thread, constructor.get_id());
    // The host wait forces deferred publication, proving the device service
    // thread can progress as well as caller-inline submission.
    IREE_ASSERT_OK(iree_hal_queue_fill_linear(
        queues_[0], {1, &start_handle, &one}, {1, &filled_handle, &one}, output,
        0, 256, &pattern, sizeof(pattern), nullptr, 0));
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
                .source_buffer = output,
                .target = observed.data(),
                .region = &download_region,
            },
    };
    IREE_ASSERT_OK(iree_hal_queue_transfer(
        queues_[1], {1, &filled_handle, &one}, {1, &done_handle, &one}, 1,
        &download, nullptr));
    IREE_ASSERT_OK(iree_hal_semaphore_signal(start, one, nullptr));
    IREE_ASSERT_OK(
        iree_hal_semaphore_wait(done, one, iree_infinite_timeout(), 0));
    for (uint32_t value : observed) {
      EXPECT_EQ(value, pattern);
    }
  }
  constructor.join();
  if (fail) {
    EXPECT_EQ(acquired.get(), nullptr);
    IREE_ASSERT_OK(AcquireQueue(acquired.out()));
  }
  ASSERT_NE(acquired.get(), nullptr);
  uint64_t two = 2;
  IREE_ASSERT_OK(iree_hal_queue_barrier(acquired, {1, &done_handle, &one},
                                        {1, &done_handle, &two}, nullptr, 0));
  IREE_ASSERT_OK(
      iree_hal_semaphore_wait(done, two, iree_infinite_timeout(), 0));
}

TEST_P(GpuNativeQueueLifetimeTest,
       ExistingQueuesPublishWhileFrontierAllocationIsHeld) {
  FrontierAllocationProgress(false);
}

TEST_P(GpuNativeQueueLifetimeTest,
       ExistingQueuesSurviveFailedFrontierAllocationAndRetry) {
  FrontierAllocationProgress(true);
}

void GpuNativeQueueLifetimeTest::AllocationReleaseProgress(
    size_t allocation_size, bool fail) {
  Ref<iree_hal_queue_t> first, second, growing;
  IREE_ASSERT_OK(AcquireQueue(first.out()));
  IREE_ASSERT_OK(AcquireQueue(second.out()));
  Ref<iree_hal_buffer_t> output;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool_, iree_hal_make_pool_reservation_request(256, 4),
      iree_infinite_timeout(), output.out()));
  Ref<iree_hal_semaphore_t> retired, filled, done;
  CreateSemaphore(retired.out());
  CreateSemaphore(filled.out());
  CreateSemaphore(done.out());
  iree_hal_semaphore_t* retired_handle = retired;
  iree_hal_semaphore_t* filled_handle = filled;
  iree_hal_semaphore_t* done_handle = done;
  uint64_t one = 1;
  IREE_ASSERT_OK(iree_hal_queue_barrier(first, {}, {1, &retired_handle, &one},
                                        nullptr, 0));
  std::jthread constructor;
  {
    HostAllocationGate::Hold hold(&host_allocation_gate_, allocation_size,
                                  fail);
    constructor = std::jthread([&] {
      auto status = AcquireQueue(growing.out());
      if (fail) {
        IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, status);
      } else {
        IREE_EXPECT_OK(status);
      }
    });
    hold.WaitEntered();
    EXPECT_EQ(host_allocation_gate_.allocation_thread, constructor.get_id());
    // Final release hands ownership to completion. At the configured live
    // limit, transient exhaustion is the only result before that exact slot
    // becomes vacant; another queue's blocked growth cannot delay the handoff.
    first.reset();
    IREE_ASSERT_OK(
        iree_hal_semaphore_wait(retired, one, iree_infinite_timeout(), 0));
    iree_async_single_frontier_t previous = {};
    ASSERT_EQ(iree_async_semaphore_query_frontier(
                  reinterpret_cast<iree_async_semaphore_t*>(retired_handle), 1,
                  iree_async_single_frontier_as_frontier(&previous)),
              1);
    Ref<iree_hal_queue_t> reused;
    IREE_ASSERT_OK(AcquireQueueWhenCapacityReturns(reused.out()));
    constexpr uint32_t pattern = 0xCAFED00D;
    IREE_ASSERT_OK(iree_hal_queue_fill_linear(
        reused, {1, &retired_handle, &one}, {1, &filled_handle, &one}, output,
        0, 256, &pattern, sizeof(pattern), nullptr, 0));
    reused.reset();
    IREE_ASSERT_OK(
        iree_hal_semaphore_wait(filled, one, iree_infinite_timeout(), 0));
    iree_async_single_frontier_t current = {};
    ASSERT_EQ(iree_async_semaphore_query_frontier(
                  reinterpret_cast<iree_async_semaphore_t*>(filled_handle), 1,
                  iree_async_single_frontier_as_frontier(&current)),
              1);
    EXPECT_EQ(current.entries[0].axis, previous.entries[0].axis);
    EXPECT_GT(current.entries[0].epoch, previous.entries[0].epoch);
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
                .source_buffer = output,
                .target = observed.data(),
                .region = &download_region,
            },
    };
    IREE_ASSERT_OK(iree_hal_queue_transfer(
        queues_[1], {1, &filled_handle, &one}, {1, &done_handle, &one}, 1,
        &download, nullptr));
    IREE_ASSERT_OK(
        iree_hal_semaphore_wait(done, one, iree_infinite_timeout(), 0));
    for (uint32_t value : observed) {
      EXPECT_EQ(value, pattern);
    }
  }
  constructor.join();
  if (fail) {
    EXPECT_EQ(growing.get(), nullptr);
    IREE_ASSERT_OK(AcquireQueue(growing.out()));
  }
  uint64_t two = 2;
  IREE_ASSERT_OK(iree_hal_queue_barrier(growing, {1, &done_handle, &one},
                                        {1, &done_handle, &two}, nullptr, 0));
  IREE_ASSERT_OK(
      iree_hal_semaphore_wait(done, two, iree_infinite_timeout(), 0));
}

TEST_P(GpuNativeQueueLifetimeTest,
       AcquiredQueueReleasesAndReusesDuringFrontierGrowth) {
  // Four coordinates expand to eight; hold the provisioned signal table.
  AllocationReleaseProgress(
      sizeof(iree_hal_amd_gpu_signal_frontiers_t) +
          options_.queue.retirement_capacity * 8 * sizeof(uint64_t),
      false);
}

TEST_P(GpuNativeQueueLifetimeTest,
       AcquiredQueueReleaseSurvivesFailedFrontierGrowthAndRetry) {
  AllocationReleaseProgress(
      sizeof(iree_hal_amd_gpu_signal_frontiers_t) +
          options_.queue.retirement_capacity * 8 * sizeof(uint64_t),
      true);
}

TEST_P(GpuNativeQueueLifetimeTest,
       AcquiredQueueReleasesAndReusesDuringSlotAllocation) {
  // The first host allocation prepares the stable coordinate before any
  // protocol/native construction or source-table expansion can begin.
  AllocationReleaseProgress(HostAllocationGate::kNext, false);
}

TEST_P(GpuNativeQueueLifetimeTest,
       AcquiredQueueReleaseSurvivesFailedSlotAllocationAndRetry) {
  AllocationReleaseProgress(HostAllocationGate::kNext, true);
}

TEST_P(GpuNativeQueueLifetimeTest, FinalReleaseContinuesEpochsAcrossSlotReuse) {
  // Keep the family at its live limit so transient exhaustion, rather than a
  // fresh coordinate, covers the completion-owned retirement interval.
  std::array<Ref<iree_hal_queue_t>, 2> sentinels;
  for (auto& sentinel : sentinels) {
    IREE_ASSERT_OK(AcquireQueue(sentinel.out()));
  }
  iree_async_single_frontier_t previous = {};
  for (uint32_t iteration = 0; iteration < 4; ++iteration) {
    iree_hal_queue_t* queue = nullptr;
    IREE_ASSERT_OK(AcquireQueueWhenCapacityReturns(&queue));
    Ref<iree_hal_semaphore_t> done;
    CreateSemaphore(done.out());
    uint64_t one = 1;
    iree_hal_semaphore_t* handle = done;
    IREE_ASSERT_OK(
        iree_hal_queue_barrier(queue, {}, {1, &handle, &one}, nullptr, 0));
    // No preceding host wait: final release transfers the complete
    // accepted-work and callback-tail join to the completion owner.
    iree_hal_queue_release(queue);
    IREE_ASSERT_OK(
        iree_hal_semaphore_wait(done, one, iree_infinite_timeout(), 0));
    iree_async_single_frontier_t completed = {};
    ASSERT_EQ(iree_async_semaphore_query_frontier(
                  reinterpret_cast<iree_async_semaphore_t*>(handle), 1,
                  iree_async_single_frontier_as_frontier(&completed)),
              1);
    if (iteration) {
      EXPECT_EQ(completed.entries[0].axis, previous.entries[0].axis);
      EXPECT_GT(completed.entries[0].epoch, previous.entries[0].epoch);
      EXPECT_TRUE(iree_async_frontier_tracker_query_epoch(
          tracker_, previous.entries[0].axis, previous.entries[0].epoch));
    }
    previous = completed;
  }
}

TEST_P(GpuNativeQueueLifetimeTest, NativeSignalReaderSurvivesProducerRelease) {
  // Occupy every other slot so replacement joins destruction of the producer.
  // Public semaphore completion alone precedes native signal retirement.
  std::array<Ref<iree_hal_queue_t>, 2> sentinels;
  for (auto& sentinel : sentinels) {
    IREE_ASSERT_OK(AcquireQueue(sentinel.out()));
  }
  Ref<iree_hal_queue_t> producer;
  IREE_ASSERT_OK(AcquireQueue(producer.out()));
  Ref<iree_hal_semaphore_t> paused, done;
  CreateSemaphore(paused.out());
  CreateSemaphore(done.out());
  iree_hal_semaphore_t* pause_handle = paused;
  iree_hal_semaphore_t* done_handle = done;
  uint64_t one = 1;
  CompletionPause pause{
      reinterpret_cast<iree_async_semaphore_t*>(pause_handle)};
  IREE_ASSERT_OK(pause.Arm(one));
  IREE_ASSERT_OK(iree_hal_queue_barrier(queues_[0], {},
                                        {1, &pause_handle, &one}, nullptr, 0));
  pause.entered.acquire();
  IREE_ASSERT_OK(iree_hal_queue_barrier(producer, {}, {1, &done_handle, &one},
                                        nullptr, 0));
  iree_hal_amd_gpu_semaphore_wait_t retained = {};
  IREE_ASSERT_OK(
      iree_hal_amd_gpu_semaphore_acquire_wait(done, one, domain_, &retained));
  std::unique_ptr<iree_hal_amd_gpu_signal_t,
                  decltype(&iree_hal_amd_gpu_signal_release)>
      reader(retained.signal, iree_hal_amd_gpu_signal_release);
  ASSERT_EQ(retained.state, IREE_HAL_AMD_GPU_SEMAPHORE_WAIT_NATIVE);
  const uint64_t address = retained.signal->device_address;
  producer.reset();
  Ref<iree_hal_queue_t> replacement;
  IREE_ASSERT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        AcquireQueue(replacement.out()));
  pause.Join();
  IREE_ASSERT_OK(AcquireQueueWhenCapacityReturns(replacement.out()));
  EXPECT_EQ(retained.signal->device_address, address);
  iree_status_code_t code = IREE_STATUS_UNKNOWN;
  EXPECT_TRUE(iree_hal_amd_gpu_signal_query_retirement(retained.signal, &code));
  EXPECT_EQ(code, IREE_STATUS_OK);
  EXPECT_EQ(*retained.signal->host_value,
            command_type() == AMDF_QUEUE_COMMAND_TYPE_GPU_AQL ? 0u : 1u);
}

TEST_P(GpuNativeQueueLifetimeTest,
       RecordedOutputSurvivesConcurrentMembershipGrowth) {
  Ref<iree_hal_buffer_t> output;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool_, iree_hal_make_pool_reservation_request(256, 4),
      iree_infinite_timeout(), output.out()));
  Ref<iree_hal_command_buffer_t> recording;
  IREE_ASSERT_OK(iree_hal_command_buffer_create(
      iree_hal_queue_family(queues_[0]), IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT,
      IREE_HAL_COMMAND_CATEGORY_TRANSFER, 0, recording.out()));
  IREE_ASSERT_OK(iree_hal_command_buffer_begin(recording));
  const uint32_t pattern = 0x1234CAFE;
  IREE_ASSERT_OK(iree_hal_command_buffer_fill_buffer_linear(
      recording, iree_hal_make_buffer_ref(output, 0, 256), &pattern,
      sizeof(pattern), 0));
  const iree_hal_barrier_t release = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_TRANSFER,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
      .flags = IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE,
  };
  IREE_ASSERT_OK(iree_hal_command_buffer_barrier(recording, &release));
  IREE_ASSERT_OK(iree_hal_command_buffer_end(recording));
  std::array<Ref<iree_hal_queue_t>, 3> acquired;
  IREE_ASSERT_OK(AcquireQueue(acquired[0].out()));
  Ref<iree_hal_semaphore_t> done;
  CreateSemaphore(done.out());
  iree_hal_semaphore_t* handle = done;
  uint64_t one = 1, two = 2, three = 3;
  std::jthread constructor;
  {
    // Hold one native allocation before it reaches libamdf. Another acquired
    // coordinate must grow the frontier, run the existing resident recording,
    // and retire its output without waiting for that constructor.
    NativeMemoryGate::Hold hold(&memory_gate_);
    constructor =
        std::jthread([&] { IREE_EXPECT_OK(AcquireQueue(acquired[1].out())); });
    hold.WaitEntered();
    IREE_ASSERT_OK(AcquireQueue(acquired[2].out()));
    IREE_ASSERT_OK(iree_hal_device_trim(device_));
    IREE_ASSERT_OK(iree_hal_queue_execute(acquired[2], {}, {1, &handle, &one},
                                          recording, {}, 0));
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
                .source_buffer = output,
                .target = observed.data(),
                .region = &download_region,
            },
    };
    IREE_ASSERT_OK(iree_hal_queue_transfer(queues_[0], {1, &handle, &one},
                                           {1, &handle, &two}, 1, &download,
                                           nullptr));
    acquired[2].reset();
    IREE_ASSERT_OK(iree_hal_device_trim(device_));
    IREE_ASSERT_OK(
        iree_hal_semaphore_wait(done, two, iree_infinite_timeout(), 0));
    for (uint32_t value : observed) {
      EXPECT_EQ(value, pattern);
    }
  }
  constructor.join();
  ASSERT_NE(acquired[1].get(), nullptr);
  // The delayed constructor catches up before accepting this frontier, which
  // transitively includes the wider coordinate of the already-released queue.
  IREE_ASSERT_OK(iree_hal_queue_barrier(acquired[1], {1, &handle, &two},
                                        {1, &handle, &three}, nullptr, 0));
  IREE_ASSERT_OK(
      iree_hal_semaphore_wait(done, three, iree_infinite_timeout(), 0));
}

TEST_P(GpuNativeQueueLifetimeTest,
       FailedDependencyPreservesBorrowedDownloadJoin) {
  struct Download {
    // Host destination retained by the source view through its final access.
    std::array<uint32_t, 16> data = {};
    // Release of the exact source view captured by the download.
    std::atomic<bool> retired = false;
    // Cleanup joins the actual download even when the completion assertion
    // fails.
    std::binary_semaphore completed{0};
  };
  struct Gates {
    // Borrowed host gates, outliving this cleanup scope.
    std::array<iree_hal_semaphore_t*, 2> semaphores;
    void Release() {
      for (auto*& semaphore : semaphores) {
        if (semaphore) {
          IREE_EXPECT_OK(iree_hal_semaphore_signal(semaphore, 1, nullptr));
          semaphore = nullptr;
        }
      }
    }
    ~Gates() { Release(); }
  };
  Ref<iree_hal_buffer_t> source;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool_, iree_hal_make_pool_reservation_request(64, 4),
      iree_infinite_timeout(), source.out()));
  Ref<iree_hal_semaphore_t> initialized;
  CreateSemaphore(initialized.out());
  uint64_t one = 1;
  iree_hal_semaphore_t* initialized_handle = initialized;
  constexpr uint32_t pattern = 0x1234CAFE;
  IREE_ASSERT_OK(iree_hal_queue_fill_linear(
      queues_[0], {}, {1, &initialized_handle, &one}, source, 0, 64, &pattern,
      sizeof(pattern), nullptr, IREE_HAL_FILL_FLAG_NONE));
  IREE_ASSERT_OK(
      iree_hal_semaphore_wait(initialized, 1, iree_infinite_timeout(), 0));
  for (bool already_failed : {false, true}) {
    for (bool failed_first : {false, true}) {
      for (bool shared_output : {false, true}) {
        for (bool transfer_join : {false, true}) {
          SCOPED_TRACE(already_failed);
          SCOPED_TRACE(failed_first);
          SCOPED_TRACE(shared_output);
          SCOPED_TRACE(transfer_join);
          Ref<iree_hal_queue_t> failing_queue;
          IREE_ASSERT_OK(AcquireQueue(failing_queue.out()));
          auto downloaded = std::make_shared<Download>();
          auto owner = std::make_unique<std::shared_ptr<Download>>(downloaded);
          Ref<iree_hal_buffer_t> view;
          IREE_ASSERT_OK(iree_hal_subspan_buffer_create_with_callback(
              source, iree_hal_buffer_byte_offset(source), 64,
              {[](void* user_data, iree_hal_buffer_t*) {
                 std::unique_ptr<std::shared_ptr<Download>> owner(
                     static_cast<std::shared_ptr<Download>*>(user_data));
                 (*owner)->retired.store(true);
                 (*owner)->completed.release();
               },
               owner.get()},
              iree_allocator_system(), view.out()));
          owner.release();
          Ref<iree_hal_semaphore_t> copy_gate, error_gate, copied, failed,
              joined;
          CreateSemaphore(copy_gate.out());
          CreateSemaphore(error_gate.out());
          CreateSemaphore(copied.out());
          CreateSemaphore(failed.out());
          CreateSemaphore(joined.out());
          iree_hal_semaphore_t* copy_gate_handle = copy_gate;
          iree_hal_semaphore_t* error_gate_handle = error_gate;
          iree_hal_semaphore_t* copied_handle = copied;
          iree_hal_semaphore_t* failed_handle = failed;
          Gates gates{{copy_gate, error_gate}};
          IREE_ASSERT_OK(iree_hal_queue_download_linear(
              queues_[0], {1, &copy_gate_handle, &one},
              {1, &copied_handle, &one}, view, 0, downloaded->data.data(), 64,
              nullptr));
          view.reset();
          const auto call = iree_hal_make_host_call(
              [](void*, const uint64_t[4], iree_hal_host_call_context_t*) {
                return iree_make_status(IREE_STATUS_DATA_LOSS,
                                        "host operation failed");
              },
              nullptr);
          const uint64_t arguments[4] = {};
          IREE_ASSERT_OK(iree_hal_queue_host_call(
              failing_queue, {1, &error_gate_handle, &one},
              {1, &failed_handle, &one}, call, arguments,
              IREE_HAL_HOST_CALL_FLAG_NONE));
          if (already_failed) {
            IREE_ASSERT_OK(iree_hal_semaphore_signal(error_gate, 1, nullptr));
            gates.semaphores[1] = nullptr;
            failing_queue.reset();
          }
          iree_hal_semaphore_t* waits[] = {
              failed_first ? failed_handle : copied_handle,
              failed_first ? copied_handle : failed_handle};
          uint64_t values[] = {1, 1};
          iree_hal_semaphore_t* output = shared_output ? copied_handle : joined;
          uint64_t output_value = shared_output ? 2 : 1;
          if (transfer_join) {
            IREE_ASSERT_OK(iree_hal_queue_transfer(
                queues_[0], {2, waits, values}, {1, &output, &output_value}, 0,
                nullptr, nullptr));
          } else {
            IREE_ASSERT_OK(iree_hal_queue_barrier(
                queues_[0], {2, waits, values}, {1, &output, &output_value},
                nullptr, IREE_HAL_QUEUE_BARRIER_FLAG_NONE));
          }
          if (!already_failed) {
            IREE_ASSERT_OK(iree_hal_semaphore_signal(error_gate, 1, nullptr));
            gates.semaphores[1] = nullptr;
            failing_queue.reset();
          }
          // Final release above transfers the producer and its signal
          // callbacks to the completion owner. This independent cold metadata
          // transaction joins publication of the consumer's admission
          // attempt, not its still-gated GPU work.
          iree_notification_t notification;
          iree_notification_initialize(&notification);
          iree_status_t admission_status =
              command_type() == AMDF_QUEUE_COMMAND_TYPE_GPU_PM4
                  ? iree_hal_amd_gpu_pm4_queue_reserve_frontiers(
                        queues_[0], static_cast<uint32_t>(queues_.size()),
                        &notification)
                  : iree_hal_amd_gpu_aql_queue_reserve_frontiers(
                        queues_[0], static_cast<uint32_t>(queues_.size()),
                        &notification);
          iree_notification_deinitialize(&notification);
          IREE_ASSERT_OK(admission_status);
          uint64_t value = UINT64_MAX;
          IREE_EXPECT_OK(iree_hal_semaphore_query(output, &value));
          EXPECT_EQ(value, 0u);
          EXPECT_FALSE(downloaded->retired.load());
          gates.Release();
          iree_status_t failure = iree_hal_semaphore_wait(
              output, output_value, iree_infinite_timeout(), 0);
#if IREE_STATUS_FEATURES & IREE_STATUS_FEATURE_ANNOTATIONS
          EXPECT_TRUE(iree_string_view_equal(iree_status_message(failure),
                                             IREE_SV("host operation failed")));
#endif
          IREE_EXPECT_STATUS_IS(IREE_STATUS_DATA_LOSS, failure);
          EXPECT_TRUE(downloaded->retired.load());
          downloaded->completed.acquire();
          for (uint32_t actual : downloaded->data) {
            EXPECT_EQ(actual, pattern);
          }
        }
      }
    }
  }
}

TEST_P(GpuNativeQueueLifetimeTest, QueueReleaseDoesNotDrainHeldAllocation) {
  Ref<iree_hal_queue_t> acquired;
  IREE_ASSERT_OK(AcquireQueue(acquired.out()));
  Ref<iree_hal_buffer_t> pending;
  Ref<iree_hal_semaphore_t> allocated, completed;
  CreateSemaphore(allocated.out());
  CreateSemaphore(completed.out());
  iree_hal_semaphore_t* allocated_handle = allocated;
  iree_hal_semaphore_t* completed_handle = completed;
  uint64_t one = 1;
  {
    NativeMemoryGate::Hold hold(&memory_gate_);
    const auto request = iree_hal_make_pool_reservation_request(4096, 4);
    IREE_ASSERT_OK(iree_hal_queue_alloca(queues_[0], {},
                                         {1, &allocated_handle, &one}, pool_, 1,
                                         &request, pending.out()));
    hold.WaitEntered();
    IREE_ASSERT_OK(iree_hal_queue_barrier(
        acquired, {}, {1, &completed_handle, &one}, nullptr, 0));
    acquired.reset();
    IREE_ASSERT_OK(
        iree_hal_semaphore_wait(completed, one, iree_infinite_timeout(), 0));
  }
  IREE_ASSERT_OK(
      iree_hal_semaphore_wait(allocated, one, iree_infinite_timeout(), 0));
}

TEST_P(GpuNativeQueueLifetimeTest,
       SupersededNativePointJoinsFutureProducerOnConsumerQueue) {
  Ref<iree_hal_buffer_t> source, output;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool_, iree_hal_make_pool_reservation_request(256, 4),
      iree_infinite_timeout(), source.out()));
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool_, iree_hal_make_pool_reservation_request(256, 4),
      iree_infinite_timeout(), output.out()));
  Ref<iree_hal_semaphore_t> paused, produced, future, joined, downloaded;
  CreateSemaphore(paused.out());
  CreateSemaphore(produced.out());
  CreateSemaphore(future.out());
  CreateSemaphore(joined.out());
  CreateSemaphore(downloaded.out());
  iree_hal_semaphore_t* paused_handle = paused;
  iree_hal_semaphore_t* produced_handle = produced;
  iree_hal_semaphore_t* future_handle = future;
  iree_hal_semaphore_t* joined_handle = joined;
  iree_hal_semaphore_t* downloaded_handle = downloaded;
  uint64_t one = 1, two = 2;
  CompletionPause pause{
      reinterpret_cast<iree_async_semaphore_t*>(paused_handle)};
  IREE_ASSERT_OK(pause.Arm(one));
  IREE_ASSERT_OK(iree_hal_queue_barrier(queues_[0], {},
                                        {1, &paused_handle, &one}, nullptr, 0));
  pause.entered.acquire();

  const uint32_t first_pattern = 0xA5C31234;
  const uint32_t second_pattern = 0xF10D5678;
  const iree_hal_barrier_t release = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_TRANSFER,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
      .flags = IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE,
  };
  const iree_hal_barrier_t acquire = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_ISSUE,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_TRANSFER,
      .flags = IREE_HAL_BARRIER_FLAG_ACQUIRE_SYSTEM_SCOPE,
  };
  const iree_hal_barrier_list_t releases = {1, &release};
  const iree_hal_barrier_list_t acquires = {1, &acquire};
  const iree_hal_queue_barriers_t release_barriers = {.after = &releases};
  const iree_hal_queue_barriers_t copy_barriers = {
      .before = &acquires,
      .after = &releases,
  };
  IREE_ASSERT_OK(iree_hal_queue_fill_linear(
      queues_[1], {}, {1, &produced_handle, &one}, source, 0, 256,
      &first_pattern, sizeof(first_pattern), &release_barriers, 0));
  IREE_ASSERT_OK(iree_hal_queue_barrier(queues_[1], {1, &produced_handle, &one},
                                        {1, &produced_handle, &two}, nullptr,
                                        0));
  iree_hal_amd_gpu_semaphore_wait_t retained = {};
  IREE_ASSERT_OK(iree_hal_amd_gpu_semaphore_acquire_wait(produced, one, domain_,
                                                         &retained));
  std::unique_ptr<iree_hal_amd_gpu_signal_t,
                  decltype(&iree_hal_amd_gpu_signal_release)>
      reader(retained.signal, iree_hal_amd_gpu_signal_release);
  ASSERT_EQ(retained.state, IREE_HAL_AMD_GPU_SEMAPHORE_WAIT_NATIVE);

  // The older native point is available, but the second producer is not. The
  // join must leave this physical queue free to publish that missing producer.
  iree_hal_semaphore_t* waits[] = {produced, future};
  uint64_t values[] = {one, one};
  IREE_ASSERT_OK(iree_hal_queue_copy_linear(
      queues_[0], {2, waits, values}, {1, &joined_handle, &one}, source, 0,
      output, 0, 128, &copy_barriers, 0));
  IREE_ASSERT_OK(iree_hal_queue_fill_linear(
      queues_[0], {}, {1, &future_handle, &one}, output, 128, 128,
      &second_pattern, sizeof(second_pattern), &release_barriers, 0));

  // Publication of the missing producer must resume the join before the held
  // host completion callback runs. The independent publication worker owns
  // this continuation; wait for its availability view, not public completion.
  Ref<iree_hal_semaphore_t> joined_submission;
  IREE_ASSERT_OK(iree_hal_amd_gpu_semaphore_acquire_submission_semaphore(
      joined, joined_submission.out()));
  IREE_ASSERT_OK(iree_hal_semaphore_wait(joined_submission, one,
                                         iree_infinite_timeout(), 0));
  iree_hal_amd_gpu_semaphore_wait_t published_join = {};
  IREE_ASSERT_OK(iree_hal_amd_gpu_semaphore_acquire_wait(joined, one, domain_,
                                                         &published_join));
  std::unique_ptr<iree_hal_amd_gpu_signal_t,
                  decltype(&iree_hal_amd_gpu_signal_release)>
      joined_reader(published_join.signal, iree_hal_amd_gpu_signal_release);
  EXPECT_EQ(published_join.state, IREE_HAL_AMD_GPU_SEMAPHORE_WAIT_NATIVE);
  uint64_t completed_value = 0;
  IREE_ASSERT_OK(iree_hal_semaphore_query(produced, &completed_value));
  EXPECT_EQ(completed_value, 0u);
  IREE_ASSERT_OK(iree_hal_semaphore_query(joined, &completed_value));
  EXPECT_EQ(completed_value, 0u);
  pause.Join();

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
              .source_buffer = output,
              .target = observed.data(),
              .region = &download_region,
          },
  };
  IREE_ASSERT_OK(iree_hal_queue_transfer(queues_[1], {1, &joined_handle, &one},
                                         {1, &downloaded_handle, &one}, 1,
                                         &download, &copy_barriers));
  IREE_ASSERT_OK(
      iree_hal_semaphore_wait(downloaded, one, iree_infinite_timeout(), 0));
  for (size_t i = 0; i < observed.size(); ++i) {
    EXPECT_EQ(observed[i], i < 32 ? first_pattern : second_pattern);
  }
  iree_status_code_t code = IREE_STATUS_UNKNOWN;
  EXPECT_TRUE(iree_hal_amd_gpu_signal_query_retirement(reader.get(), &code));
  EXPECT_EQ(code, IREE_STATUS_OK);
}

INSTANTIATE_TEST_SUITE_P(NativeProtocols, GpuNativeQueueLifetimeTest,
                         ::testing::Values(AMDF_QUEUE_COMMAND_TYPE_GPU_PM4,
                                           AMDF_QUEUE_COMMAND_TYPE_GPU_AQL));

}  // namespace
}  // namespace iree::hal::amd::gpu::cts
