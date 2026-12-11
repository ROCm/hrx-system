// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/execution/queues.h"

#include <algorithm>
#include <memory>
#include <thread>
#include <vector>

#include "iree/base/tooling/flags.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/runtime/device/device.h"
#include "loom/runtime/execution/execution.h"
#include "loom/runtime/testing/device.h"

IREE_FLAG(string, execution_device_uri, "",
          "Device URI for the execution queue inventory tests.");

namespace {

TEST(ExecutionQueuesTest, NullLifetimeOperations) {
  loom_runtime_execution_queues_retain(nullptr);
  loom_runtime_execution_queues_release(nullptr);
}

class ExecutionQueuesTest : public ::testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(loom_runtime_host_create(2, nullptr, nullptr,
                                            iree_allocator_system(), &host_));
    IREE_ASSERT_OK(loom_runtime_test_driver_acquire(host_, &driver_));
    const loom_runtime_device_options_t options = {
        .driver = driver_,
        .uri = FLAG_execution_device_uri[0]
                   ? iree_make_cstring_view(FLAG_execution_device_uri)
                   : loom_runtime_test_device()->device_uri,
    };
    IREE_ASSERT_OK(loom_runtime_device_group_allocate(
        host_, 1, &options, iree_allocator_system(), &group_));
    auto* owner = loom_runtime_device_group_at(group_, 0);
    device_ = loom_runtime_device_handle(owner);
    dispatch_family_ =
        iree_hal_queue_family(loom_runtime_device_dispatch_queue(owner));
    transfer_family_ = dispatch_family_;
    if (GetParam()) {
      transfer_family_ = nullptr;
      const auto* spec =
          iree_hal_device_spec_queues(iree_hal_device_spec(device_));
      for (iree_host_size_t i = 0; i < spec->family_count; ++i) {
        const auto* family = iree_hal_device_queue_family(device_, i);
        if (family != dispatch_family_ &&
            (spec->families[i].provisioned_queue_count ||
             iree_any_bit_set(
                 spec->families[i].flags,
                 IREE_HAL_QUEUE_FAMILY_SPEC_FLAG_DYNAMIC_ACQUISITION)) &&
            iree_all_bits_set(spec->families[i].role_flags,
                              IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_TRANSFER)) {
          transfer_family_ = family;
          break;
        }
      }
      if (!transfer_family_) {
        GTEST_SKIP() << "Device has no separate available transfer family";
      }
      if (!(iree_hal_queue_family_spec(transfer_family_)->role_flags &
            IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_DISPATCH)) {
        EXPECT_FALSE(iree_hal_queue_family_spec(
                         iree_hal_queue_family(
                             loom_runtime_device_transfer_queue(owner)))
                         ->role_flags &
                     IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_DISPATCH);
      }
    }
    dispatch_count_ = std::min(
        2u, iree_hal_queue_family_spec(dispatch_family_)->maximum_queue_count);
    ASSERT_GT(dispatch_count_, 0u);
    transfer_count_ =
        dispatch_family_ == transfer_family_
            ? dispatch_count_
            : std::max(1u, iree_hal_queue_family_spec(transfer_family_)
                               ->provisioned_queue_count);
    // The enclosing device uses the default singleton inventory. On a family
    // limited to two live queues this exact two-queue inventory can initialize
    // only if default device construction did not acquire the second queue.
    IREE_ASSERT_OK(loom_runtime_execution_queues_create(
        dispatch_family_, transfer_family_, dispatch_count_,
        iree_allocator_system(), &queues_));
    iree_hal_queue_t* primary_dispatch =
        loom_runtime_execution_queues_dispatch_queue(queues_);
    iree_hal_queue_t* primary_transfer =
        loom_runtime_execution_queues_transfer_queue(queues_);
    const uint32_t capture_count = std::max(dispatch_count_, transfer_count_);
    for (uint32_t i = 0; i < capture_count; ++i) {
      auto binding = loom_runtime_execution_queues_acquire(queues_);
      bindings_.push_back(binding);
      ASSERT_LT(binding.dispatch_ordinal, dispatch_count_);
      ASSERT_LT(binding.transfer_ordinal, transfer_count_);
      if (dispatch_queues_.size() <= binding.dispatch_ordinal) {
        dispatch_queues_.resize(binding.dispatch_ordinal + 1);
      }
      if (transfer_queues_.size() <= binding.transfer_ordinal) {
        transfer_queues_.resize(binding.transfer_ordinal + 1);
      }
      dispatch_queues_[binding.dispatch_ordinal] = binding.dispatch;
      transfer_queues_[binding.transfer_ordinal] = binding.transfer;
    }
    while (!bindings_.empty()) {
      ReleaseLast();
    }
    ASSERT_EQ(dispatch_queues_.size(), dispatch_count_);
    ASSERT_EQ(transfer_queues_.size(), transfer_count_);
    for (uint32_t i = 0; i < dispatch_count_; ++i) {
      ASSERT_NE(dispatch_queues_[i], nullptr);
      for (uint32_t j = 0; j < i; ++j) {
        EXPECT_NE(dispatch_queues_[i], dispatch_queues_[j]);
      }
    }
    for (uint32_t i = 0; i < transfer_count_; ++i) {
      ASSERT_NE(transfer_queues_[i], nullptr);
      for (uint32_t j = 0; j < i; ++j) {
        EXPECT_NE(transfer_queues_[i], transfer_queues_[j]);
      }
    }
    EXPECT_EQ(primary_dispatch, dispatch_queues_[0]);
    EXPECT_EQ(primary_transfer, transfer_queues_[0]);
    if (iree_hal_queue_family_spec(dispatch_family_)->provisioned_queue_count) {
      EXPECT_EQ(
          primary_dispatch,
          iree_hal_device_queue(
              device_, iree_hal_queue_family_ordinal(dispatch_family_), 0));
    }
    if (iree_hal_queue_family_spec(transfer_family_)->provisioned_queue_count) {
      EXPECT_EQ(
          primary_transfer,
          iree_hal_device_queue(
              device_, iree_hal_queue_family_ordinal(transfer_family_), 0));
    }
    const iree_hal_pool_family_access_t families[] = {
        {
            .family = dispatch_family_,
            .usage =
                IREE_HAL_BUFFER_USAGE_STORAGE | IREE_HAL_BUFFER_USAGE_TRANSFER,
        },
        {.family = transfer_family_, .usage = IREE_HAL_BUFFER_USAGE_TRANSFER},
    };
    const iree_hal_pool_scope_t scope = {
        .family_count = dispatch_family_ == transfer_family_ ? 1u : 2u,
        .families = families,
    };
    const iree_hal_slab_pool_options_t pool_options = {};
    IREE_ASSERT_OK(iree_hal_slab_pool_create(
        loom_runtime_device_group(owner), scope, &pool_options,
        iree_allocator_system(), &storage_pool_));
    const iree_hal_asan_pool_options_t asan_options = {};
    IREE_ASSERT_OK(loom_runtime_workspace_create(
        loom_runtime_device_group(owner), storage_pool_, &asan_options,
        {this, WorkspaceAllocate}, &workspace_));
    IREE_ASSERT_OK(iree_hal_semaphore_create(
        device_, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
        IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &completion_));
  }

  void TearDown() override {
    for (auto binding : bindings_) {
      loom_runtime_execution_binding_release(binding);
    }
    loom_runtime_execution_release(execution_);
    loom_runtime_execution_queues_release(queues_);
    loom_runtime_workspace_release(workspace_);
    iree_hal_pool_release(storage_pool_);
    iree_hal_semaphore_release(completion_);
    IREE_EXPECT_OK(loom_runtime_device_group_free(group_));
    iree_hal_driver_release(driver_);
    loom_runtime_host_release(host_);
  }

  static iree_status_t WorkspaceAllocate(void* self,
                                         iree_allocator_command_t command,
                                         const void* parameters,
                                         void** inout_pointer) {
    auto* test = static_cast<ExecutionQueuesTest*>(self);
    if (test->fail_scope_ && command != IREE_ALLOCATOR_COMMAND_FREE) {
      return iree_status_from_code(IREE_STATUS_RESOURCE_EXHAUSTED);
    }
    const auto allocator = iree_allocator_system();
    return allocator.ctl(allocator.self, command, parameters, inout_pointer);
  }

  using Buffer =
      std::unique_ptr<iree_hal_buffer_t, decltype(&iree_hal_buffer_release)>;

  Buffer Allocate(iree_hal_pool_t* pool, iree_device_size_t length) {
    iree_hal_buffer_t* buffer = nullptr;
    IREE_EXPECT_OK(iree_hal_pool_allocate_buffer(
        pool, iree_hal_make_pool_reservation_request(length, 16),
        iree_infinite_timeout(), &buffer));
    return Buffer(buffer, iree_hal_buffer_release);
  }

  loom_runtime_execution_binding_t Acquire() {
    auto binding = loom_runtime_execution_queues_acquire(queues_);
    bindings_.push_back(binding);
    return binding;
  }

  void ReleaseLast() {
    loom_runtime_execution_binding_release(bindings_.back());
    bindings_.pop_back();
  }

  void Check(loom_runtime_execution_binding_t binding, uint32_t dispatch,
             uint32_t transfer) {
    EXPECT_EQ(iree_hal_queue_family(binding.dispatch), dispatch_family_);
    EXPECT_EQ(iree_hal_queue_family(binding.transfer), transfer_family_);
    EXPECT_EQ(binding.dispatch, dispatch_queues_[dispatch]);
    EXPECT_EQ(binding.transfer, transfer_queues_[transfer]);
    EXPECT_EQ(binding.dispatch_ordinal, dispatch);
    EXPECT_EQ(binding.transfer_ordinal, transfer);
    for (auto* queue : {binding.dispatch, binding.transfer}) {
      ++completion_value_;
      const iree_hal_semaphore_list_t signals = {1, &completion_,
                                                 &completion_value_};
      IREE_ASSERT_OK(iree_hal_queue_barrier(
          queue, iree_hal_semaphore_list_empty(), signals, nullptr,
          IREE_HAL_QUEUE_BARRIER_FLAG_NONE));
      IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
          signals, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
    }
  }

  // Workers and I/O services enclosing every device and queue lifetime.
  loom_runtime_host_t* host_ = nullptr;
  // Physical driver selected by the linked target test leaf.
  iree_hal_driver_t* driver_ = nullptr;
  // Sealed device group enclosing all submissions and workspace captures.
  loom_runtime_device_group_t* group_ = nullptr;
  // Borrowed physical device shared by both selected families.
  iree_hal_device_t* device_ = nullptr;
  // Borrowed dispatch family.
  const iree_hal_queue_family_t* dispatch_family_ = nullptr;
  // Borrowed transfer family, optionally distinct from dispatch.
  const iree_hal_queue_family_t* transfer_family_ = nullptr;
  // Inventory dispatch count, including a dynamically acquired singleton.
  uint32_t dispatch_count_ = 0;
  // Inventory transfer count, including a dynamically acquired singleton.
  uint32_t transfer_count_ = 0;
  // Shared queue inventory whose returned bindings are the test subject.
  loom_runtime_execution_queues_t* queues_ = nullptr;
  // Exact dispatch queues in inventory ordinal order.
  std::vector<iree_hal_queue_t*> dispatch_queues_;
  // Exact transfer queues in inventory ordinal order.
  std::vector<iree_hal_queue_t*> transfer_queues_;
  // Owned bindings, including any left live by a failed assertion.
  std::vector<loom_runtime_execution_binding_t> bindings_;
  // Owned model execution used to exercise final-reference and failure paths.
  loom_runtime_execution_t* execution_ = nullptr;
  // Real backing admitted on both explicitly selected families.
  iree_hal_pool_t* storage_pool_ = nullptr;
  // Shared workspace with a controllable allocation dependency.
  loom_runtime_workspace_t* workspace_ = nullptr;
  // Owner-thread failure injection for execution's workspace-scope allocation.
  bool fail_scope_ = false;
  // Completion proof for real submissions on each selected queue.
  iree_hal_semaphore_t* completion_ = nullptr;
  // Monotonic value, joined before another queue signals the next value.
  uint64_t completion_value_ = 0;
};

TEST_P(ExecutionQueuesTest, RejectsInvalidDispatchCountBeforePublication) {
  loom_runtime_execution_queues_t* invalid = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_runtime_execution_queues_create(dispatch_family_, transfer_family_,
                                           /*dispatch_count=*/0,
                                           iree_allocator_system(), &invalid));
  EXPECT_EQ(invalid, nullptr);

  const iree_host_size_t unavailable_count =
      static_cast<iree_host_size_t>(
          iree_hal_queue_family_spec(dispatch_family_)->maximum_queue_count) +
      1;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      loom_runtime_execution_queues_create(dispatch_family_, transfer_family_,
                                           unavailable_count,
                                           iree_allocator_system(), &invalid));
  EXPECT_EQ(invalid, nullptr);
}

TEST_P(ExecutionQueuesTest, BalancesLiveBindingsAcrossFixedInventory) {
  const uint32_t count = std::max(dispatch_count_, transfer_count_) + 1;
  for (uint32_t i = 0; i < count; ++i) {
    ASSERT_NO_FATAL_FAILURE(
        Check(Acquire(), i % dispatch_count_, i % transfer_count_));
  }
}

TEST_P(ExecutionQueuesTest, TransferPlacementCountsTheWholeBatch) {
  const auto binding = Acquire();
  constexpr size_t kLimit = 64 * 1024;
  auto buffer = Allocate(storage_pool_, kLimit + 1);
  ASSERT_NE(buffer, nullptr);
  std::vector<uint8_t> data(kLimit / 2);
  const uint8_t fill = 0xC5;
  const iree_hal_transfer_region_t empty_region = {};
  const iree_hal_transfer_region_t upload_region = {data.size(), 1, 1};
  iree_hal_fill_region_t fill_region = {data.size(), 1, 1};
  iree_hal_transfer_operation_t batch[] = {
      {
          .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
          .download = {.region = &empty_region},
      },
      {
          .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
          .upload =
              {
                  .source = data.data(),
                  .target_buffer = buffer.get(),
                  .region = &upload_region,
              },
      },
      {
          .type = IREE_HAL_TRANSFER_OPERATION_TYPE_FILL,
          .fill =
              {
                  .target_buffer = buffer.get(),
                  .target_offset = data.size(),
                  .region = &fill_region,
                  .pattern = &fill,
                  .pattern_length = 1,
              },
      },
  };
  auto plan = loom_runtime_execution_binding_plan_transfer(
      &binding, IREE_ARRAYSIZE(batch), batch);
  EXPECT_EQ(plan.queue, binding.dispatch);
  EXPECT_TRUE(plan.capture_uploads);
  ++fill_region.row_length;
  plan = loom_runtime_execution_binding_plan_transfer(
      &binding, IREE_ARRAYSIZE(batch), batch);
  EXPECT_EQ(plan.queue, binding.transfer);
  EXPECT_FALSE(plan.capture_uploads);
}

TEST_P(ExecutionQueuesTest, CopiesHonorSourceAndTargetFamilyGrants) {
  if (dispatch_family_ == transfer_family_) {
    GTEST_SKIP() << "One family";
  }
  constexpr size_t kLength = 128 * 1024;
  auto shared = Allocate(storage_pool_, kLength);
  ASSERT_NE(shared, nullptr);
  const iree_hal_pool_family_access_t access[] = {
      {
          .family = dispatch_family_,
          .usage = IREE_HAL_BUFFER_USAGE_TRANSFER_SOURCE,
      },
      {
          .family = transfer_family_,
          .usage = IREE_HAL_BUFFER_USAGE_TRANSFER_TARGET,
      },
  };
  const iree_hal_pool_scope_t scope = {
      .family_count = IREE_ARRAYSIZE(access),
      .families = access,
  };
  const iree_hal_slab_pool_options_t options = {};
  iree_hal_pool_t* pool = nullptr;
  IREE_ASSERT_OK(iree_hal_slab_pool_create(
      loom_runtime_device_group(loom_runtime_device_group_at(group_, 0)), scope,
      &options, iree_allocator_system(), &pool));
  const std::unique_ptr<iree_hal_pool_t, decltype(&iree_hal_pool_release)>
      owner(pool, iree_hal_pool_release);
  auto restricted = Allocate(pool, kLength);
  ASSERT_NE(restricted, nullptr);
  const auto binding = Acquire();
  iree_hal_transfer_operation_t crossed[2] = {};
  crossed[0].type = IREE_HAL_TRANSFER_OPERATION_TYPE_COPY;
  crossed[0].copy.source_buffer = restricted.get();
  crossed[0].copy.target_buffer = shared.get();
  crossed[1].type = IREE_HAL_TRANSFER_OPERATION_TYPE_COPY;
  crossed[1].copy.source_buffer = shared.get();
  crossed[1].copy.target_buffer = restricted.get();
  iree_hal_transfer_region_t region = {kLength, 1, 1};
  crossed[0].copy.region = crossed[1].copy.region = &region;
  for (size_t length : {kLength, size_t{4}}) {
    region.row_length = length;
    EXPECT_EQ(
        loom_runtime_execution_binding_plan_transfer(&binding, 1, &crossed[0])
            .queue,
        binding.dispatch);
    EXPECT_EQ(
        loom_runtime_execution_binding_plan_transfer(&binding, 1, &crossed[1])
            .queue,
        binding.transfer);
  }
  // Combining the two short copies requires opposite families even though
  // their byte ranges are disjoint. The batch must fail as a unit.
  crossed[1].copy.source_offset = crossed[1].copy.target_offset = 4;
  IREE_ASSERT_OK(loom_runtime_execution_create(
      queues_, workspace_, iree_allocator_system(), &execution_));
  const auto before = loom_runtime_execution_frontier(execution_);
  uint64_t value = 0;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_PERMISSION_DENIED,
      loom_runtime_execution_transfer(execution_, IREE_ARRAYSIZE(crossed),
                                      crossed, &value));
  EXPECT_EQ(loom_runtime_execution_frontier(execution_).values[0],
            before.values[0]);
}

TEST_P(ExecutionQueuesTest, ControlUploadsCaptureBeforeTheirDeviceWait) {
  IREE_ASSERT_OK(loom_runtime_execution_create(
      queues_, workspace_, iree_allocator_system(), &execution_));
  // Exercise the ordinary control packet and a larger list of sparse writes.
  for (size_t count : {2u, 65u}) {
    std::vector<uint32_t> words(count);
    std::vector<uint32_t> result(count);
    std::vector<iree_hal_transfer_operation_t> uploads(count);
    const size_t length = count * sizeof(uint32_t);
    auto buffer = Allocate(storage_pool_, length);
    ASSERT_NE(buffer, nullptr);
    const iree_hal_transfer_region_t upload_region = {sizeof(uint32_t), 1, 1};
    for (size_t i = 0; i < count; ++i) {
      words[i] = 0x13240000u + i;
      uploads[i] = {
          .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
          .upload =
              {
                  .source = &words[i],
                  .target_buffer = buffer.get(),
                  .target_offset = i * sizeof(uint32_t),
                  .region = &upload_region,
              },
      };
    }
    const auto expected = words;
    ++completion_value_;
    IREE_ASSERT_OK(loom_runtime_execution_barrier(
        execution_, {1, &completion_, &completion_value_}));
    uint64_t work = 0, feedback = 0;
    iree_status_t status = loom_runtime_execution_transfer(
        execution_, uploads.size(), uploads.data(), &work);
    std::fill(words.begin(), words.end(), 0xDEADBEEFu);
    const iree_hal_transfer_region_t download_region = {length, 1, 1};
    const iree_hal_transfer_operation_t download = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
        .download =
            {
                .source_buffer = buffer.get(),
                .target = result.data(),
                .region = &download_region,
            },
    };
    if (iree_status_is_ok(status)) {
      status =
          loom_runtime_execution_feedback(execution_, 1, &download, &feedback);
    }
    IREE_ASSERT_OK(iree_status_join(
        status,
        iree_hal_semaphore_signal(completion_, completion_value_, nullptr)));
    EXPECT_EQ(loom_runtime_execution_frontier(execution_).values[0], work);
    IREE_ASSERT_OK(loom_runtime_execution_feedback_wait(execution_, feedback));
    EXPECT_EQ(result, expected);
  }
}

TEST_P(ExecutionQueuesTest, ReloadsReuseQueuesBesideLivePeer) {
  ASSERT_NO_FATAL_FAILURE(Check(Acquire(), 0, 0));
  for (uint32_t i = 0; i < 4; ++i) {
    ASSERT_NO_FATAL_FAILURE(
        Check(Acquire(), 1 % dispatch_count_, 1 % transfer_count_));
    ReleaseLast();
  }
}

TEST_P(ExecutionQueuesTest, BindingKeepsInventoryAlive) {
  const auto binding = Acquire();
  loom_runtime_execution_queues_release(queues_);
  queues_ = nullptr;
  ASSERT_NO_FATAL_FAILURE(Check(binding, 0, 0));
}

TEST_P(ExecutionQueuesTest, FinalExecutionReferenceReturnsBinding) {
  IREE_ASSERT_OK(loom_runtime_execution_create(
      queues_, workspace_, iree_allocator_system(), &execution_));
  loom_runtime_execution_retain(execution_);
  loom_runtime_execution_release(execution_);
  ASSERT_NO_FATAL_FAILURE(
      Check(Acquire(), 1 % dispatch_count_, 1 % transfer_count_));
  // Final release may run in a result's completion callback while the model
  // owner binds another execution. It publishes no device-completion signal.
  std::thread release(
      [execution = execution_] { loom_runtime_execution_release(execution); });
  execution_ = nullptr;
  Acquire();
  ReleaseLast();
  release.join();
  ASSERT_NO_FATAL_FAILURE(Check(Acquire(), 0, 0));
}

TEST_P(ExecutionQueuesTest, ConstructionFailureReturnsBinding) {
  ASSERT_NO_FATAL_FAILURE(Check(Acquire(), 0, 0));
  fail_scope_ = true;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      loom_runtime_execution_create(queues_, workspace_,
                                    iree_allocator_system(), &execution_));
  fail_scope_ = false;
  EXPECT_EQ(execution_, nullptr);
  ASSERT_NO_FATAL_FAILURE(
      Check(Acquire(), 1 % dispatch_count_, 1 % transfer_count_));
  ReleaseLast();
  IREE_ASSERT_OK(loom_runtime_execution_create(
      queues_, workspace_, iree_allocator_system(), &execution_));
  IREE_ASSERT_OK(loom_runtime_execution_barrier(
      execution_, iree_hal_semaphore_list_empty()));
  IREE_ASSERT_OK(loom_runtime_execution_drain(execution_));
}

INSTANTIATE_TEST_SUITE_P(SeparateTransferFamily, ExecutionQueuesTest,
                         ::testing::Bool());

}  // namespace
