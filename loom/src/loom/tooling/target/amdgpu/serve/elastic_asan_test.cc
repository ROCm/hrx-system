// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <atomic>
#include <cstdlib>
#include <filesystem>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/runtime/parameter/residency.h"
#include "loom/runtime/testing/compiler.h"
#include "loom/runtime/testing/device.h"
#include "loom/runtime/testing/jit.h"

namespace loom_runtime::testing {
namespace {

constexpr uint64_t kPoison = 0xfa;

class ElasticAsanTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto allocator = iree_allocator_system();
    IREE_ASSERT_OK(loom_runtime_test_host_create(1, allocator, &host_));
    iree_hal_driver_t* driver = nullptr;
    IREE_ASSERT_OK(loom_runtime_test_driver_acquire(host_, &driver));
    const loomc_sanitizer_options_t policy = {
        .type = LOOMC_STRUCTURE_TYPE_SANITIZER_OPTIONS,
        .structure_size = sizeof(loomc_sanitizer_options_t),
        .checks = LOOMC_SANITIZER_CHECK_ACCESS,
    };
    const loom_runtime_device_options_t options = {
        .driver = driver,
        .uri = loom_runtime_test_device()->device_uri,
        .event_sink = {Observe, this},
        .kernel_sanitizer = &policy,
    };
    iree::Status status = loom_runtime_device_group_allocate(
        host_, 1, &options, allocator, &group_);
    iree_hal_driver_release(driver);
    // The device rejects GPU ASan without native shader notifications or
    // when host ThreadSanitizer occupies the shadow address space.
    if (status.code() == iree::StatusCode::kUnimplemented) {
      ASSERT_EQ(group_, nullptr);
      GTEST_SKIP() << status.ToString();
    }
    IREE_ASSERT_OK(status);
    const loom_runtime_pool_options_t pool_options = {
        .elastic = true,
        .weight_slab_size = 2 << 20,
        .state_slab_size = 64 << 10,
        .memory_limit = 16 << 20,
    };
    IREE_ASSERT_OK(loom_runtime_device_group_create_pool(
        group_, {IREE_SV("pool"), 1}, &pool_options, &owner_));
    pool_ = loom_runtime_pool_memory(owner_);
    auto* device = loom_runtime_device_group_at(group_, 0);
    IREE_ASSERT_OK(
        loom_runtime_device_create_execution(device, owner_, &execution_));
    const char* path = std::getenv("LOOM_ELASTIC_ASAN_SOURCE");
    ASSERT_NE(path, nullptr);
    const auto location = std::filesystem::absolute(path).string();
    const auto source = iree_make_cstring_view(location.c_str());
    const loom_runtime_sources_t sources = {.count = 1, .values = &source};
    IREE_ASSERT_OK(
        loom_runtime_device_create_jit(device, &sources, &compilation_, &jit_));
    const loomc_config_options_t config = {
        nullptr, 0, {}, LOOMC_CONFIG_POLICY_FLAG_REQUIRE_RESOLVED};
    loom_runtime_test_compilation_t job;
    job.jit = jit_;
    job.direct_dispatch = true;
    job.root = IREE_SV("inspect");
    job.config = &config;
    job.Start(loom_runtime_host_executor(host_));
    IREE_ASSERT_OK(job.Await(&stage_));
  }

  void TearDown() override {
    loom_runtime_jit_stage_free(stage_);
    loom_runtime_jit_release(jit_);
    loom_runtime_execution_release(execution_);
    IREE_EXPECT_OK(loom_runtime_device_group_free(group_));
    loom_runtime_host_release(host_);
  }

  static void Observe(void* user_data, const iree_hal_device_event_t* event) {
    auto* self = static_cast<ElasticAsanTest*>(user_data);
    if (event->type != IREE_HAL_DEVICE_EVENT_TYPE_ASAN_REPORT) {
      iree_hal_device_event_sink_publish(iree_hal_device_event_sink_stderr(),
                                         event);
      ADD_FAILURE() << "unexpected device event";
      return;
    }
    const auto* report = reinterpret_cast<const iree_hal_device_asan_report_t*>(
        event->payload.data);
    EXPECT_EQ(report->access_kind, IREE_HAL_DEVICE_ASAN_ACCESS_KIND_WRITE);
    EXPECT_EQ(report->access_length, 4u);
    self->shadow_ = report->shadow_value;
    ++self->reports_;
  }

  // Inspect actual GPU shadow without performing the application access.
  // The completed submission joins report delivery before each observation.
  void Inspect(iree_hal_buffer_t* buffer, uint64_t offset, uint64_t expected) {
    SCOPED_TRACE(offset);
    const unsigned before = reports_;
    const iree_hal_buffer_binding_t binding = {buffer, offset, 8};
    iree_hal_buffer_ref_t scratch;
    uint64_t completion = 0;
    IREE_ASSERT_OK(loom_runtime_dispatch_issue(
        loom_runtime_jit_stage_dispatch(stage_), execution_, {1, &binding},
        &scratch, &completion));
    IREE_ASSERT_OK(loom_runtime_execution_wait(execution_, completion));
    EXPECT_EQ(reports_.load(), before + (expected != 0));
    if (expected) {
      EXPECT_EQ(shadow_.load(), expected);
    }
  }

  // Host I/O and compiler executor outliving the group.
  loom_runtime_host_t* host_ = nullptr;
  // Device and its checked virtual pools.
  loom_runtime_device_group_t* group_ = nullptr;
  // Borrowed serving owner for the queue and permanent stores.
  loom_runtime_pool_t* owner_ = nullptr;
  // Borrowed physical admission domain.
  loom_runtime_memory_pool_t* pool_ = nullptr;
  // Accounts for standalone and arena views.
  loom_runtime_storage_statistics_t statistics_ = {};
  // Submission and retirement timelines used for each observation.
  loom_runtime_execution_t* execution_ = nullptr;
  // Receives diagnostics throughout compiler ownership.
  loom_runtime_compilation_report_t compilation_ = {};
  // Catalog using the device's kernel sanitizer policy.
  loom_runtime_jit_t* jit_ = nullptr;
  // Compiled assertion over a single binding.
  loom_runtime_jit_stage_t* stage_ = nullptr;
  // Last invalid granule observed by the device callback.
  std::atomic<uint64_t> shadow_ = 0;
  // Number of reported failing assertions.
  std::atomic<unsigned> reports_ = 0;
};

TEST_F(ElasticAsanTest, DedicatedWorkspacePricesAndChecksBothRedzones) {
  auto* workspace = loom_runtime_pool_workspace(owner_);
  const uint64_t page = loom_runtime_pool_weight_geometry(owner_).minimum_size;
  const auto request = iree_hal_make_pool_reservation_request(page, 256);
  uint64_t price = 0;
  IREE_ASSERT_OK(
      loom_runtime_workspace_prepare_buffer(workspace, &request, &price));
  EXPECT_GT(price, page);
  iree_hal_buffer_t* buffer = nullptr;
  IREE_ASSERT_OK(
      loom_runtime_execution_alloca(execution_, 1, &request, &buffer));
  const auto ready = loom_runtime_execution_allocation_frontier(execution_);
  IREE_ASSERT_OK(loom_runtime_execution_wait(execution_, ready.values[0]));
  EXPECT_EQ(loom_runtime_workspace_memory_usage(workspace).committed_bytes,
            price);
  const auto view = iree_hal_buffer_virtual_view(buffer);
  ASSERT_NE(view.root, nullptr);
  ASSERT_GE(view.byte_offset, 8u);
  Inspect(&view.root->buffer, view.byte_offset - 8, kPoison);
  Inspect(buffer, page - 8, 0);
  Inspect(&view.root->buffer, view.byte_offset + page, kPoison);
  uint64_t released = 0;
  IREE_ASSERT_OK(
      loom_runtime_execution_dealloca(execution_, buffer, &released));
  iree_hal_buffer_release(buffer);
  IREE_ASSERT_OK(loom_runtime_execution_wait(execution_, released));
}

TEST_F(ElasticAsanTest, QueuePublishesAndRetiresOnlyTheRequestedBytes) {
  const auto request = iree_hal_make_pool_reservation_request(13, 256);
  iree_hal_buffer_t* buffer = nullptr;
  IREE_ASSERT_OK(loom_runtime_execution_alloca_from_pool(
      execution_, loom_runtime_pool_storage(owner_), 1, &request, &buffer));
  const auto ready = loom_runtime_execution_allocation_frontier(execution_);
  IREE_ASSERT_OK(loom_runtime_execution_wait(execution_, ready.values[0]));
  Inspect(buffer, 0, 0);
  const auto view = iree_hal_buffer_virtual_view(buffer);
  ASSERT_NE(view.root, nullptr);
  auto* root = &view.root->buffer;
  iree_hal_buffer_retain(root);
  Inspect(root, view.byte_offset + 8, 5);
  uint64_t released = 0;
  IREE_ASSERT_OK(
      loom_runtime_execution_dealloca(execution_, buffer, &released));
  iree_hal_buffer_release(buffer);
  IREE_ASSERT_OK(loom_runtime_execution_wait(execution_, released));
  Inspect(root, view.byte_offset, kPoison);
  iree_hal_buffer_release(root);
}

TEST_F(ElasticAsanTest, BoundsFollowGrowthRelocationAndRebind) {
  const auto geometry = loom_runtime_pool_state_geometry(owner_);
  const uint64_t page = geometry.mapping_size;
  loom_runtime_virtual_buffer_t* cache = nullptr;
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate(pool_, geometry, 13, 256,
                                                      &statistics_, &cache));
  auto* first = loom_runtime_virtual_buffer_handle(cache);
  Inspect(first, 0, kPoison);
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_commit(cache, 0, 13));
  Inspect(first, 8, 5);
  for (uint64_t length : {21, 9}) {
    loom_runtime_memory_operation_t* operation = nullptr;
    IREE_ASSERT_OK(loom_runtime_virtual_buffer_grow_async(
        cache, length, nullptr, 0, nullptr, 0, &operation));
    ASSERT_EQ(operation, nullptr);
    EXPECT_EQ(loom_runtime_virtual_buffer_handle(cache), first);
    Inspect(first, 8, 0);
    Inspect(first, 16, 5);
  }

  iree_hal_buffer_retain(first);
  loom_runtime_memory_operation_t* relocation = nullptr;
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_grow_async(
      cache, page + 13, nullptr, 0, nullptr, 0, &relocation));
  ASSERT_NE(relocation, nullptr);
  loom_runtime_memory_operation_await(relocation);
  IREE_ASSERT_OK(loom_runtime_memory_operation_query_status(relocation));
  loom_runtime_memory_operation_free(relocation);
  auto* moved = loom_runtime_virtual_buffer_handle(cache);
  ASSERT_NE(moved, first);
  Inspect(first, 0, kPoison);
  iree_hal_buffer_release(first);
  Inspect(moved, page - 8, 0);
  Inspect(moved, page, kPoison);
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_commit(cache, page, 13));
  Inspect(moved, page + 8, 5);
  IREE_ASSERT_OK(
      loom_runtime_test_buffer_trim(pool_, cache, page, IREE_HAL_WHOLE_BUFFER));
  Inspect(moved, page, kPoison);
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_commit(cache, page, 13));
  Inspect(moved, page + 8, 5);
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_free(cache));
}

TEST_F(ElasticAsanTest, ReusedArenaRangePreservesNeighborBounds) {
  const auto geometry = loom_runtime_pool_weight_geometry(owner_);
  loom_runtime_memory_arena_t* arena = nullptr;
  IREE_ASSERT_OK(loom_runtime_memory_arena_allocate(
      pool_, geometry, 2 * geometry.minimum_size, &arena));
  loom_runtime_virtual_buffer_t* neighbor = nullptr;
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate_in_arena(
      arena, 15, 256, &statistics_, &neighbor));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_commit(neighbor, 0, 15));
  for (uint64_t length : {13, 9, 16}) {
    SCOPED_TRACE(length);
    loom_runtime_virtual_buffer_t* child = nullptr;
    IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate_in_arena(
        arena, length, 256, &statistics_, &child));
    auto* handle = loom_runtime_virtual_buffer_handle(child);
    Inspect(handle, 8, kPoison);
    IREE_ASSERT_OK(loom_runtime_virtual_buffer_commit(child, 0, length));
    Inspect(handle, 8, length % 8);
    IREE_ASSERT_OK(
        loom_runtime_test_buffer_trim(pool_, child, 0, IREE_HAL_WHOLE_BUFFER));
    IREE_ASSERT_OK(loom_runtime_virtual_buffer_free(child));
    Inspect(loom_runtime_virtual_buffer_handle(neighbor), 8, 7);
  }
  IREE_ASSERT_OK(
      loom_runtime_test_buffer_trim(pool_, neighbor, 0, IREE_HAL_WHOLE_BUFFER));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_free(neighbor));
  loom_runtime_memory_arena_free(arena);
}

TEST_F(ElasticAsanTest, DeniedPlacementCannotQuarantineAnUnbackedParent) {
  ASSERT_GT(loom_runtime_memory_pool_asan(pool_)->quarantine_size, 0u);
  const uint64_t limit = loom_runtime_memory_pool_limit(pool_);
  loom_runtime_virtual_buffer_t* private_state = nullptr;
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate(
      pool_, loom_runtime_pool_state_geometry(owner_), limit, 256, &statistics_,
      &private_state));
  const loom_runtime_memory_range_t extra = {private_state, 0, limit};
  const auto request = iree_hal_make_pool_reservation_request(13, 256);
  loom_runtime_retirement_t retirement;
  loom_runtime_retirement_initialize(&retirement);
  iree_hal_buffer_t* buffer = nullptr;
  auto* target = &buffer;
  auto acquire = [&](iree_host_size_t range_count) {
    loom_runtime_storage_acquisition_t* pending = nullptr;
    IREE_RETURN_IF_ERROR(loom_runtime_residency_acquire_storage(
        loom_runtime_pool_residency_cache(owner_), &retirement,
        {1, &request, &target, range_count, &extra}, &pending));
    return loom_runtime_test_storage_await(loom_runtime_pool_workspace(owner_),
                                           pending);
  };
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, acquire(1));
  ASSERT_EQ(buffer, nullptr);
  EXPECT_TRUE(loom_runtime_retirement_is_idle(&retirement));
  EXPECT_EQ(loom_runtime_virtual_pool_source_memory_usage(
                loom_runtime_pool_storage(owner_))
                .reserved_bytes,
            0u);
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_free(private_state));

  IREE_ASSERT_OK(acquire(0));
  ASSERT_NE(buffer, nullptr);
  EXPECT_EQ(loom_runtime_virtual_pool_source_memory_usage(
                loom_runtime_pool_storage(owner_))
                .committed_bytes,
            loom_runtime_pool_weight_geometry(owner_).minimum_size);
  Inspect(buffer, 0, 0);
  const auto view = iree_hal_buffer_virtual_view(buffer);
  ASSERT_NE(view.root, nullptr);
  auto* root = &view.root->buffer;
  iree_hal_buffer_retain(root);
  Inspect(root, view.byte_offset + 8, 5);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION,
                        loom_runtime_device_group_free(group_));
  iree_hal_buffer_release(buffer);
  loom_runtime_retirement_await(&retirement);
  Inspect(root, view.byte_offset, kPoison);
  iree_hal_buffer_release(root);
  loom_runtime_retirement_deinitialize(&retirement);
}

}  // namespace
}  // namespace loom_runtime::testing
