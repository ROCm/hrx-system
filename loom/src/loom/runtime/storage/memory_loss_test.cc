// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <array>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "iree/hal/memory/cpu_slab_provider.h"
#include "iree/hal/memory/passthrough_pool.h"
#include "iree/hal/testing/deferred_pool.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/runtime/device/device.h"
#include "loom/runtime/execution/execution.h"
#include "loom/runtime/host/host.h"
#include "loom/runtime/storage/load.h"
#include "loom/runtime/storage/memory.h"
#include "loom/runtime/storage/native_batch.h"

namespace {

// The dependency owns real shared sections, including their native geometry
// and mapping bindings. A selected failed release consumes the caller's slab
// but keeps its native backing until fixture destruction. No pool statistics,
// queue behavior, virtual mappings, or admission decisions are replaced.
class RetainingProvider : public iree_hal_slab_provider_t {
 public:
  explicit RetainingProvider(iree_hal_slab_provider_t* source)
      : source_(source) {
    iree_hal_slab_provider_initialize(&vtable_, iree_allocator_system(), this);
  }

  ~RetainingProvider() {
    EXPECT_EQ(held_, nullptr);
    for (const auto& slab : abandoned_) {
      iree_hal_slab_provider_release_slab_sync(source_, &slab, nullptr);
    }
    iree_hal_slab_provider_release(source_);
  }

  void HoldNextRelease() {
    std::lock_guard<std::mutex> lock(mutex_);
    hold_release_ = true;
  }

  void AbandonHeldRelease() {
    iree_hal_slab_release_request_t* request;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      condition_.wait(lock, [&] { return held_ != nullptr; });
      request = std::exchange(held_, nullptr);
    }
    iree_hal_slab_release_info_t info = {};
    for (iree_host_size_t i = 0; i < request->count; ++i) {
      info = iree_hal_slab_release_info_join(info, Abandon(request->slabs[i]));
    }
    request->completion.fn(request->completion.user_data, info);
  }

  void FailNextConstruction() { fail_construction_.store(true); }

 private:
  iree_hal_slab_release_info_t Abandon(const iree_hal_slab_t& slab) {
    abandoned_.push_back(slab);
    return {iree_make_status(IREE_STATUS_INTERNAL,
                             "native section release retained its backing"),
            slab.native_allocation.byte_length};
  }

  static iree_status_t Acquire(iree_hal_slab_provider_t* base,
                               iree_device_size_t length,
                               iree_device_size_t alignment,
                               iree_hal_slab_t* out_slab,
                               iree_hal_slab_release_info_t* out_release_info) {
    auto* self = static_cast<RetainingProvider*>(base);
    IREE_RETURN_IF_ERROR(iree_hal_slab_provider_acquire_slab_sync(
        self->source_, length, alignment, out_slab, out_release_info));
    if (self->fail_construction_.exchange(false)) {
      *out_release_info = self->Abandon(*out_slab);
      *out_slab = {};
      return iree_make_status(
          IREE_STATUS_RESOURCE_EXHAUSTED,
          "construction failed after acquiring %" PRIdsz " bytes", length);
    }
    return iree_ok_status();
  }

  static iree_hal_slab_release_info_t Release(iree_hal_slab_provider_t* base,
                                              const iree_hal_slab_t* slab) {
    iree_hal_slab_release_info_t info = {};
    iree_hal_slab_provider_release_slab_sync(
        static_cast<RetainingProvider*>(base)->source_, slab, &info);
    return info;
  }

  // Shared native source, consumed by this fixture's final destruction.
  iree_hal_slab_provider_t* source_;
  // Actual backing excluded from reuse until after the accounting owner dies.
  std::vector<iree_hal_slab_t> abandoned_;
  // Controls a selected unpublished construction failure on the task worker.
  std::atomic<bool> fail_construction_ = false;
  // Protects capture of an asynchronous release without blocking its worker.
  std::mutex mutex_;
  // Joins the selected release's arrival with the test's explicit completion.
  std::condition_variable condition_;
  // The next release transfers its completion descriptor to held_.
  bool hold_release_ = false;
  // Borrowed caller-owned request, retained until the test completes it.
  iree_hal_slab_release_request_t* held_ = nullptr;

  // All ordinary operations preserve the real shared provider's behavior.
  static const iree_hal_slab_provider_vtable_t vtable_;
};

const iree_hal_slab_provider_vtable_t RetainingProvider::vtable_ = {
    .destroy =
        [](iree_hal_slab_provider_t* base) {
          delete static_cast<RetainingProvider*>(base);
        },
    .query_allocation_cost =
        [](iree_hal_slab_provider_t* base, iree_hal_slab_request_t request,
           uint64_t* out_length) {
          return iree_hal_slab_provider_query_allocation_cost(
              static_cast<RetainingProvider*>(base)->source_, request,
              out_length);
        },
    .acquire_slabs =
        [](iree_hal_slab_provider_t* base,
           iree_hal_slab_acquire_request_t* request) {
          iree_hal_slab_provider_acquire_slabs_inline(base, request, Acquire,
                                                      Release);
        },
    .release_slabs =
        [](iree_hal_slab_provider_t* base,
           iree_hal_slab_release_request_t* request) {
          auto* self = static_cast<RetainingProvider*>(base);
          {
            std::lock_guard<std::mutex> lock(self->mutex_);
            if (std::exchange(self->hold_release_, false)) {
              self->held_ = request;
              self->condition_.notify_one();
              return;
            }
          }
          iree_hal_slab_provider_release_slabs(self->source_, request);
        },
    .wrap_buffer =
        [](iree_hal_slab_provider_t* base, const iree_hal_slab_t* slab,
           iree_device_size_t offset, iree_device_size_t length,
           iree_hal_memory_access_t access, iree_hal_buffer_usage_t usage,
           iree_hal_buffer_release_callback_t callback,
           iree_hal_buffer_t** out_buffer) {
          return iree_hal_slab_provider_wrap_buffer(
              static_cast<RetainingProvider*>(base)->source_, slab, offset,
              length, access, usage, callback, out_buffer);
        },
    .validate_asan_options =
        [](const iree_hal_slab_provider_t* base,
           const iree_hal_asan_pool_options_t* options) {
          return iree_hal_slab_provider_validate_asan_options(
              static_cast<const RetainingProvider*>(base)->source_, options);
        },
    .prefault =
        [](iree_hal_slab_provider_t* base, const iree_hal_slab_t* slab,
           iree_device_size_t offset, iree_device_size_t length) {
          iree_hal_slab_provider_prefault(
              static_cast<RetainingProvider*>(base)->source_, slab, offset,
              length);
        },
    .trim =
        [](iree_hal_slab_provider_t* base, iree_hal_pool_trim_flags_t flags) {
          iree_hal_slab_provider_trim(
              static_cast<RetainingProvider*>(base)->source_, flags);
        },
    .query_stats =
        [](const iree_hal_slab_provider_t* base,
           iree_hal_slab_provider_visited_set_t* visited,
           iree_hal_slab_provider_stats_t* out_stats) {
          iree_hal_slab_provider_query_stats(
              static_cast<const RetainingProvider*>(base)->source_, visited,
              out_stats);
        },
    .query_properties =
        [](const iree_hal_slab_provider_t* base,
           iree_hal_slab_provider_properties_t* out_properties) {
          iree_hal_slab_provider_query_properties(
              static_cast<const RetainingProvider*>(base)->source_,
              out_properties);
        },
};

class MemoryLossTest : public ::testing::Test {
 protected:
  iree_status_t CreateSource(iree_hal_pool_t* prototype,
                             iree_hal_pool_t** out_pool) {
    const iree_hal_passthrough_pool_options_t options = {
        .memory_contract = prototype->memory_contract,
        .epoch_query = prototype->epoch_query,
    };
    return iree_hal_passthrough_pool_create(
        options, provider_, prototype->notification,
        prototype->frontier_tracker, iree_allocator_system(), out_pool);
  }

  iree_status_t Trim(loom_runtime_virtual_buffer_t* buffer) {
    const loom_runtime_memory_range_t range = {buffer, 0, kSlabSize};
    loom_runtime_memory_operation_t* operation = nullptr;
    iree_status_t status = loom_runtime_memory_pool_trim_async(
        pool_, 1, &range, nullptr, 0, &operation);
    loom_runtime_memory_operation_await(operation);
    status = iree_status_join(
        status, loom_runtime_memory_operation_query_status(operation));
    loom_runtime_memory_operation_free(operation);
    return iree_status_join(status, loom_runtime_memory_pool_await(pool_));
  }

  void SetUp() override {
    loom_runtime_host_t* host = nullptr;
    IREE_ASSERT_OK(loom_runtime_host_create(1, nullptr, nullptr,
                                            iree_allocator_system(), &host));
    const loom_runtime_device_options_t options = {
        .driver = loom_runtime_host_task_driver(host),
        .uri = IREE_SV("task"),
    };
    auto status = loom_runtime_device_group_allocate(
        host, 1, &options, iree_allocator_system(), &group_);
    loom_runtime_host_release(host);
    IREE_ASSERT_OK(status);
    auto* device = loom_runtime_device_group_at(group_, 0);
    const loom_runtime_pool_options_t storage_options = {};
    loom_runtime_pool_t* storage_owner = nullptr;
    IREE_ASSERT_OK(loom_runtime_device_group_create_pool(
        group_, {IREE_SV("pool"), 1}, &storage_options, &storage_owner));
    IREE_ASSERT_OK(loom_runtime_device_create_execution(device, storage_owner,
                                                        &execution_));
    auto* group = loom_runtime_device_group(device);
    auto* queue = loom_runtime_device_transfer_queue(device);
    iree_hal_pool_family_access_t family = {
        .family = iree_hal_queue_family(queue),
        .usage = IREE_HAL_BUFFER_USAGE_TRANSFER,
        .interfaces = UINT64_C(1) << IREE_HAL_BUFFER_INTERFACE_MAPPING_SOURCE,
    };
    iree_hal_pool_scope_t scope = {.family_count = 1, .families = &family};
    iree_hal_pool_t* source = nullptr;
    const iree_hal_slab_pool_options_t source_options = {};
    IREE_ASSERT_OK(iree_hal_slab_pool_create(group, scope, &source_options,
                                             iree_allocator_system(), &source));
    iree_hal_slab_provider_t* shared = nullptr;
    IREE_ASSERT_OK(
        iree_hal_shared_slab_provider_create(iree_allocator_system(), &shared));
    provider_ = new RetainingProvider(shared);
    status = CreateSource(source, &source_);
    iree_hal_pool_release(source);
    IREE_ASSERT_OK(status);
    family.interfaces = 0;
    iree_hal_virtual_buffer_capabilities_t capabilities;
    IREE_ASSERT_OK(iree_hal_virtual_buffer_query_capabilities(
        group, scope, {1, &source_}, iree_allocator_system(), &capabilities));
    IREE_ASSERT_OK(loom_runtime_memory_pool_query_geometry(
        &capabilities, source_, kSlabSize, &geometry_));
    IREE_ASSERT_OK(loom_runtime_memory_pool_allocate(
        group, scope, source_, queue, geometry_, geometry_,
        {.limit_bytes = 3 * kSlabSize}, iree_allocator_system(), &pool_));
    for (auto& buffer : buffers_) {
      IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate(
          pool_, geometry_, kSlabSize, 64, &statistics_, &buffer));
    }
  }

  void TearDown() override {
    IREE_EXPECT_OK(loom_runtime_execution_drain(execution_));
    for (auto* buffer : buffers_) {
      IREE_EXPECT_OK(loom_runtime_virtual_buffer_free(buffer));
    }
    loom_runtime_memory_pool_trim(pool_, 0);
    IREE_EXPECT_OK(loom_runtime_memory_pool_await(pool_));
    const auto statistics = loom_runtime_memory_pool_statistics(pool_);
    EXPECT_EQ(statistics.committed_bytes, statistics.abandoned_bytes);
    EXPECT_EQ(statistics.releasing_bytes, 0u);
    loom_runtime_memory_pool_free(pool_);
    iree_hal_pool_release(source_);
    // Only now may fixture teardown dispose the retained native payload. It
    // never supplies recovery credit to the production accounting owner.
    iree_hal_slab_provider_release(provider_);
    loom_runtime_execution_release(execution_);
    IREE_EXPECT_OK(loom_runtime_device_group_free(group_));
  }

  void CheckContents(size_t index, uint32_t value, bool fill = false) {
    auto* buffer = loom_runtime_virtual_buffer_handle(buffers_[index]);
    std::array<uint32_t, 16> observed = {};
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
                    .target = observed.data(),
                    .region = &operations_region_1,
                },
        },
    };
    uint64_t completion = 0;
    if (fill) {
      IREE_ASSERT_OK(loom_runtime_execution_transfer(execution_, 1, operations,
                                                     &completion));
    }
    IREE_ASSERT_OK(loom_runtime_execution_transfer(
        execution_, 1, operations + 1, &completion));
    IREE_ASSERT_OK(loom_runtime_execution_wait(execution_, completion));
    for (auto word : observed) {
      EXPECT_EQ(word, value);
    }
  }

  iree_status_t Prepare(uint64_t count,
                        loom_runtime_memory_admission_t* out_admission) {
    // Quote each additional root from the still-unbacked fourth reservation.
    const auto unit =
        loom_runtime_virtual_buffer_missing_demand(buffers_.back());
    loom_runtime_memory_demand_t demand = {};
    for (uint64_t i = 0; i < count; ++i) {
      loom_runtime_memory_demand_add(&demand, unit);
    }
    return loom_runtime_memory_pool_prepare(pool_, demand, out_admission);
  }

  void ExpectLoss(iree_status_t status) {
#if IREE_STATUS_FEATURES & IREE_STATUS_FEATURE_ANNOTATIONS
    const std::string text = iree::Status::ToString(status);
    EXPECT_NE(text.find(std::to_string(kSlabSize)), std::string::npos);
    EXPECT_NE(text.find(std::to_string(3 * kSlabSize)), std::string::npos);
#endif  // IREE_STATUS_FEATURE_ANNOTATIONS
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INTERNAL, status);
  }

  // Exact source/target-compatible physical unit for the three-unit cap.
  static constexpr uint64_t kSlabSize = 256 * 1024;
  // Task execution and progress owners, outliving every pool and reservation.
  loom_runtime_device_group_t* group_ = nullptr;
  // Real transfer timeline used to verify mapped output after loss and reuse.
  loom_runtime_execution_t* execution_ = nullptr;
  // Dependency retaining native payload, outliving the accounting owner.
  RetainingProvider* provider_ = nullptr;
  // Real source pool which publishes loss and capacity notifications.
  iree_hal_pool_t* source_ = nullptr;
  // Serialized serving admission owner under test.
  loom_runtime_memory_pool_t* pool_ = nullptr;
  // Qualified native replacement geometry used by all reservations.
  loom_runtime_memory_geometry_t geometry_ = {};
  // Logical accounting shared by this fixture's reservations.
  loom_runtime_storage_statistics_t statistics_ = {};
  // Three initially live roots and a fourth which can reuse surviving backing.
  std::array<loom_runtime_virtual_buffer_t*, 4> buffers_ = {};
};

class FreshStorageTest : public MemoryLossTest {
 protected:
  void CreateDeferred(iree::hal::testing::DeferredBackingPool** pool,
                      loom_runtime_allocation_source_t* source) {
    iree_hal_pool_t* backing = nullptr;
    IREE_ASSERT_OK(CreateSource(source_, &backing));
    auto status =
        iree::hal::testing::DeferredBackingPool::Create(backing, pool);
    iree_hal_pool_release(backing);
    IREE_ASSERT_OK(status);
    (*pool)->capabilities.physical_capacity = kSlabSize;
    IREE_ASSERT_OK(loom_runtime_allocation_source_initialize(
        *pool, &(*pool)->capabilities, kSlabSize, iree_allocator_system(),
        source));
  }

  void SetUp() override {
    ASSERT_NO_FATAL_FAILURE(MemoryLossTest::SetUp());
    loom_runtime_retirement_initialize(&retirement_);
    ASSERT_NO_FATAL_FAILURE(CreateDeferred(&deferred_, &host_));
  }

  void TearDown() override {
    EXPECT_EQ(pending_, nullptr);
    iree_hal_buffer_release(output_);
    EXPECT_TRUE(loom_runtime_retirement_is_idle(&retirement_));
    loom_runtime_retirement_deinitialize(&retirement_);
    loom_runtime_allocation_source_deinitialize(&fixed_);
    iree_hal_pool_release(other_);
    loom_runtime_allocation_source_deinitialize(&host_);
    iree_hal_pool_release(deferred_);
    MemoryLossTest::TearDown();
  }

  void Prepare() {
    const loom_runtime_native_batch_t batch = {.source = &host_, .count = 1};
    IREE_ASSERT_OK(loom_runtime_native_acquisition_allocate(
        &batch, &retirement_, observer_, iree_allocator_system(), &pending_));
    loom_runtime_native_acquisition_set(pending_, 0, {kSlabSize, 256},
                                        &output_);
    loom_runtime_allocation_requests_t requests;
    IREE_ASSERT_OK(loom_runtime_native_acquisition_quote(pending_, &requests));
    IREE_ASSERT_OK(
        loom_runtime_allocation_admit(&host_, nullptr, 0, 0, requests));
    EXPECT_EQ(iree_hal_memory_budget_charged(host_.budget), kSlabSize);
  }

  void PrepareThree(iree_hal_buffer_t* (&outputs)[3]) {
    ASSERT_NO_FATAL_FAILURE(CreateDeferred(&other_, &fixed_));
    host_.next = &fixed_;
    const loom_runtime_native_batch_t last = {.source = &host_, .count = 1};
    const loom_runtime_native_batch_t second = {
        .source = &fixed_,
        .count = 1,
        .next = &last,
    };
    const loom_runtime_native_batch_t first = {
        .source = &host_,
        .count = 1,
        .next = &second,
    };
    IREE_ASSERT_OK(loom_runtime_native_acquisition_allocate(
        &first, &retirement_, observer_, iree_allocator_system(), &pending_));
    for (size_t i = 0; i < IREE_ARRAYSIZE(outputs); ++i) {
      loom_runtime_native_acquisition_set(pending_, i, {kSlabSize / 4, 256},
                                          &outputs[i]);
    }
    loom_runtime_allocation_requests_t requests;
    IREE_ASSERT_OK(loom_runtime_native_acquisition_quote(pending_, &requests));
    IREE_ASSERT_OK(
        loom_runtime_allocation_admit(&host_, nullptr, 0, 0, requests));
    deferred_->defer = other_->defer = true;
  }

  // One physical source serving successive independent registrations.
  loom_runtime_allocation_source_t host_ = {};
  // Controls acceptance independently of native release and settlement.
  iree::hal::testing::DeferredBackingPool* deferred_ = nullptr;
  // Independent source between two purchases on the first source.
  loom_runtime_allocation_source_t fixed_ = {};
  // Controls acceptance and completion of the middle batch.
  iree::hal::testing::DeferredBackingPool* other_ = nullptr;
  // Joins exported buffer ownership separately from physical return.
  loom_runtime_retirement_t retirement_;
  // Private registration, cleared on terminal owner advance.
  loom_runtime_native_acquisition_t* pending_ = nullptr;
  // Stable slot that must stay empty on failure and cancellation.
  iree_hal_buffer_t* output_ = nullptr;
  // Completions from the inline provider, including explicitly resumed work.
  int wakes_ = 0;
  // Completion schedules the owner once for the whole acquisition.
  const loom_runtime_wake_callback_t observer_ = {
      [](void* data) { ++*static_cast<int*>(data); }, &wakes_};
};

TEST_F(FreshStorageTest, RejectionReturnsTailAndJoinsEarlierAcceptance) {
  iree_hal_buffer_t* outputs[3] = {};
  ASSERT_NO_FATAL_FAILURE(PrepareThree(outputs));
  other_->reject_next_acquisition = true;
  loom_runtime_storage_load_t load = {
      .native = std::exchange(pending_, nullptr),
  };
  iree_status_t status = iree_ok_status();
  ASSERT_FALSE(loom_runtime_storage_load_advance(&load, &status));
  IREE_ASSERT_OK(status);
  EXPECT_EQ(iree_hal_memory_budget_charged(host_.budget), kSlabSize / 4);
  EXPECT_EQ(iree_hal_memory_budget_charged(fixed_.budget), 0u);
  EXPECT_EQ(wakes_, 0);
  // Stopping the load during this join must preserve the provider's refusal.
  status = iree_status_from_code(IREE_STATUS_CANCELLED);
  EXPECT_FALSE(loom_runtime_storage_load_advance(&load, &status));
  deferred_->CompleteOne();
  EXPECT_EQ(wakes_, 1);
  EXPECT_TRUE(loom_runtime_storage_load_advance(&load, &status));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, status);
  for (auto* output : outputs) {
    EXPECT_EQ(output, nullptr);
  }
  EXPECT_EQ(iree_hal_memory_budget_charged(host_.budget), 0u);
  EXPECT_EQ(iree_hal_memory_budget_charged(fixed_.budget), 0u);
}

TEST_F(FreshStorageTest, CancellationJoinsIndependentCompletions) {
  iree_hal_buffer_t* outputs[3] = {};
  ASSERT_NO_FATAL_FAILURE(PrepareThree(outputs));
  IREE_ASSERT_OK(loom_runtime_native_acquisition_advance(&pending_, false));
  ASSERT_NE(pending_, nullptr);
  other_->CompleteOne();
  deferred_->CompleteOne();
  IREE_ASSERT_OK(loom_runtime_native_acquisition_advance(&pending_, true));
  ASSERT_NE(pending_, nullptr);
  EXPECT_EQ(wakes_, 0);
  deferred_->CompleteOne();
  EXPECT_EQ(wakes_, 1);
  IREE_ASSERT_OK(loom_runtime_native_acquisition_advance(&pending_, false));
  EXPECT_EQ(pending_, nullptr);
  for (auto* output : outputs) {
    EXPECT_EQ(output, nullptr);
  }
  EXPECT_EQ(iree_hal_memory_budget_charged(host_.budget), 0u);
  EXPECT_EQ(iree_hal_memory_budget_charged(fixed_.budget), 0u);
}

TEST_F(FreshStorageTest, CreditFollowsAcceptanceAndLastView) {
  ASSERT_NO_FATAL_FAILURE(Prepare());
  IREE_ASSERT_OK(loom_runtime_native_acquisition_advance(&pending_, true));
  EXPECT_EQ(iree_hal_memory_budget_charged(host_.budget), 0u);
  EXPECT_EQ(wakes_, 0);

  ASSERT_NO_FATAL_FAILURE(Prepare());
  deferred_->reject_next_acquisition = true;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      loom_runtime_native_acquisition_advance(&pending_, false));
  EXPECT_EQ(iree_hal_memory_budget_charged(host_.budget), 0u);
  EXPECT_EQ(wakes_, 0);
  EXPECT_EQ(output_, nullptr);

  ASSERT_NO_FATAL_FAILURE(Prepare());
  deferred_->defer = true;
  IREE_ASSERT_OK(loom_runtime_native_acquisition_advance(&pending_, false));
  ASSERT_NE(pending_, nullptr);
  deferred_->FailOne();
  EXPECT_EQ(wakes_, 1);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      loom_runtime_native_acquisition_advance(&pending_, true));
  EXPECT_EQ(iree_hal_memory_budget_charged(host_.budget), 0u);
  EXPECT_EQ(output_, nullptr);

  ASSERT_NO_FATAL_FAILURE(Prepare());
  deferred_->defer = false;
  IREE_ASSERT_OK(loom_runtime_native_acquisition_advance(&pending_, false));
  EXPECT_EQ(wakes_, 2);
  EXPECT_EQ(pending_, nullptr);
  ASSERT_NE(output_, nullptr);
  EXPECT_FALSE(loom_runtime_retirement_is_idle(&retirement_));
  EXPECT_EQ(iree_hal_memory_budget_charged(host_.budget), kSlabSize);
  iree_hal_buffer_release(std::exchange(output_, nullptr));
  EXPECT_TRUE(loom_runtime_retirement_is_idle(&retirement_));
  EXPECT_EQ(iree_hal_memory_budget_charged(host_.budget), 0u);
}

TEST_F(FreshStorageTest, AcceptedCancellationPreservesLostNativeCharge) {
  ASSERT_NO_FATAL_FAILURE(Prepare());
  deferred_->defer = true;
  IREE_ASSERT_OK(loom_runtime_native_acquisition_advance(&pending_, false));
  IREE_ASSERT_OK(loom_runtime_native_acquisition_advance(&pending_, true));
  ASSERT_NE(pending_, nullptr);
  EXPECT_EQ(wakes_, 0);
  deferred_->CompleteOne();
  EXPECT_EQ(wakes_, 1);
  provider_->HoldNextRelease();
  IREE_ASSERT_OK(loom_runtime_native_acquisition_advance(&pending_, false));
  EXPECT_EQ(pending_, nullptr);
  EXPECT_EQ(output_, nullptr);
  EXPECT_TRUE(loom_runtime_retirement_is_idle(&retirement_));
  EXPECT_EQ(iree_hal_memory_budget_charged(host_.budget), kSlabSize);

  loom_runtime_allocation_request_t next = {
      .source = &host_,
      .cost = kSlabSize,
  };
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      loom_runtime_allocation_admit(&host_, nullptr, 0, 0, {1, &next}));
  provider_->AbandonHeldRelease();
  EXPECT_EQ(iree_hal_memory_budget_abandoned(host_.budget), kSlabSize);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INTERNAL,
      loom_runtime_allocation_admit(&host_, nullptr, 0, 0, {1, &next}));
  EXPECT_EQ(next.credit.budget, nullptr);
}

TEST_F(MemoryLossTest, AcceptedWaitEndsWithoutSpendingLostCapacity) {
  for (size_t i = 0; i < 3; ++i) {
    IREE_ASSERT_OK(
        loom_runtime_virtual_buffer_commit(buffers_[i], 0, kSlabSize));
    CheckContents(i, 100 + i, true);
  }

  IREE_ASSERT_OK(Trim(buffers_[2]));
  provider_->HoldNextRelease();
  loom_runtime_memory_pool_trim(pool_, 2 * kSlabSize);
  loom_runtime_memory_admission_t admission;
  IREE_EXPECT_OK(Prepare(1, &admission));
  EXPECT_EQ(admission, LOOM_RUNTIME_MEMORY_ADMISSION_DEFERRED);
  const auto waiting = loom_runtime_memory_pool_statistics(pool_);
  EXPECT_EQ(waiting.committed_bytes, 3 * kSlabSize);
  EXPECT_EQ(waiting.releasing_bytes, kSlabSize);
  EXPECT_EQ(waiting.abandoned_bytes, 0u);
  provider_->AbandonHeldRelease();
  IREE_ASSERT_OK(loom_runtime_memory_pool_await(pool_));
  EXPECT_FALSE(loom_runtime_memory_pool_is_pending(pool_));
  const auto lost = loom_runtime_memory_pool_statistics(pool_);
  EXPECT_EQ(lost.committed_bytes, 3 * kSlabSize);
  EXPECT_EQ(lost.releasing_bytes, 0u);
  EXPECT_EQ(lost.abandoned_bytes, kSlabSize);
  EXPECT_EQ(lost.released_bytes, kSlabSize);
  ExpectLoss(Prepare(1, &admission));
  EXPECT_EQ(admission, LOOM_RUNTIME_MEMORY_ADMISSION_CAPACITY);
  // Even recovering the lost unit could not satisfy this larger request.
  IREE_EXPECT_OK(Prepare(2, &admission));
  EXPECT_EQ(admission, LOOM_RUNTIME_MEMORY_ADMISSION_CAPACITY);
  IREE_EXPECT_OK(loom_runtime_memory_pool_query_status(pool_));

  IREE_ASSERT_OK(Trim(buffers_[0]));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_commit(buffers_[3], 0, kSlabSize));
  CheckContents(3, 999, true);
  CheckContents(1, 101);
  EXPECT_EQ(loom_runtime_memory_pool_statistics(pool_).committed_bytes,
            3 * kSlabSize);
}

TEST_F(MemoryLossTest, FailedConstructionChargesLossWithoutLogicalReturns) {
  provider_->FailNextConstruction();
  auto status = loom_runtime_virtual_buffer_commit(buffers_[0], 0, kSlabSize);
#if IREE_STATUS_FEATURES & IREE_STATUS_FEATURE_ANNOTATIONS
  const std::string diagnostic = iree::Status::ToString(status);
  const std::string size = std::to_string(kSlabSize);
  EXPECT_NE(diagnostic.find(size), std::string::npos);
  EXPECT_EQ(diagnostic.find(size), diagnostic.rfind(size));
#endif  // IREE_STATUS_FEATURE_ANNOTATIONS
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, status);
  IREE_ASSERT_OK(loom_runtime_memory_pool_await(pool_));
  const auto failed = loom_runtime_memory_pool_statistics(pool_);
  EXPECT_EQ(failed.committed_bytes, kSlabSize);
  EXPECT_EQ(failed.abandoned_bytes, kSlabSize);
  EXPECT_EQ(failed.pending_bytes, 0u);
  EXPECT_EQ(failed.releasing_bytes, 0u);
  EXPECT_EQ(failed.released_bytes, 0u);
  EXPECT_EQ(statistics_.committed_bytes, 0u);
  loom_runtime_memory_admission_t admission;
  ExpectLoss(Prepare(3, &admission));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_commit(buffers_[1], 0, kSlabSize));
  CheckContents(1, 123, true);
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_commit(buffers_[2], 0, kSlabSize));
  CheckContents(2, 456, true);
  ExpectLoss(Prepare(1, &admission));
}

}  // namespace
