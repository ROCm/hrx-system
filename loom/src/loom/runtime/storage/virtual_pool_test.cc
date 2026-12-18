// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/storage/load.h"
#include "loom/runtime/storage/memory_test_fixture.h"
#include "loom/runtime/storage/native_batch.h"

namespace {

using VirtualPoolTest = loom_runtime::testing::memory::MemoryTest;
using DeviceMemoryTest = loom_runtime::testing::memory::DeviceMemoryTest;
using loom_runtime::testing::memory::kMemoryTestSlabSize;

TEST_F(VirtualPoolTest, RoundsRequestsToWholeNativeExtents) {
  auto geometry = loom_runtime_pool_weight_geometry(storage_owner);
  // A backing source may require a larger minimum allocation than its mapping
  // alignment. Logical rounding still matches the independently reusable slot.
  geometry.minimum_size = 3 * geometry.granularity;
  geometry.backing_size =
      iree_max(geometry.backing_size, 4 * geometry.granularity);
  IREE_ASSERT_OK(loom_runtime_virtual_pool_allocate(
      pool, geometry, iree_allocator_system(), &virtual_pool));
  const uint64_t extent = geometry.minimum_size;
  const std::array<std::array<uint64_t, 2>, 6> cases = {{
      {0, 0},
      {1, extent},
      {extent - 1, extent},
      {extent, extent},
      {extent + 1, 2 * extent},
      {2 * extent, 2 * extent},
  }};
  for (const auto& [length, expected] : cases) {
    EXPECT_EQ(loom_runtime_virtual_pool_round_size(virtual_pool, length),
              expected);
  }
  EXPECT_EQ(loom_runtime_virtual_pool_round_size(virtual_pool, UINT64_MAX),
            UINT64_MAX);
}

class PermanentStorageTest : public VirtualPoolTest {
 protected:
  void CreateStorage() {
    ASSERT_NO_FATAL_FAILURE(CreateVirtualPool(true));
    IREE_ASSERT_OK(
        loom_runtime_virtual_pool_create_source(virtual_pool, &source));
    IREE_ASSERT_OK(loom_runtime_residency_cache_allocate(
        pool, virtual_workspace, source, iree_allocator_system(), &cache));
    loom_runtime_retirement_initialize(&retirement);
  }

  void TearDown() override {
    if (cache) {
      EXPECT_TRUE(loom_runtime_retirement_is_idle(&retirement));
      loom_runtime_retirement_deinitialize(&retirement);
      loom_runtime_residency_cache_free(cache);
    }
    VirtualPoolTest::TearDown();
  }

  iree_hal_pool_t* source = nullptr;
  loom_runtime_residency_cache_t* cache = nullptr;
  loom_runtime_retirement_t retirement;
};

TEST_F(PermanentStorageTest, AdmitsActualParentGrowthTogether) {
  ASSERT_NO_FATAL_FAILURE(
      UseBacking(false, 3 * kSlabSize / 2, nullptr, kSlabSize));
  ASSERT_NO_FATAL_FAILURE(CreateStorage());
  const iree_hal_pool_reservation_request_t requests[] = {{kSlabSize, 256},
                                                          {256, 256}};
  iree_hal_buffer_t* buffers[2] = {};
  iree_hal_buffer_t** targets[] = {&buffers[0], &buffers[1]};
  loom_runtime_storage_acquisition_t* acquisition = nullptr;

  // The requested bytes fit. The two physical parents do not.
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        loom_runtime_residency_acquire_storage(
                            cache, &retirement,
                            {2, requests, targets, 0, nullptr}, &acquisition));
  EXPECT_EQ(acquisition, nullptr);
  EXPECT_EQ(buffers[0], nullptr);
  EXPECT_EQ(buffers[1], nullptr);
  EXPECT_TRUE(loom_runtime_retirement_is_idle(&retirement));
  EXPECT_EQ(loom_runtime_memory_pool_statistics(pool).peak_bytes, 0u);
  EXPECT_EQ(
      loom_runtime_virtual_pool_source_memory_usage(source).reserved_bytes, 0u);

  // A private mapping required at initialization has the same obligation.
  const auto geometry = loom_runtime_pool_state_geometry(storage_owner);
  const auto page = geometry.minimum_size;
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate(
      pool, geometry, kSlabSize, 256, &statistics[0], &first));
  const loom_runtime_memory_range_t private_range = {first, 0, page};
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      loom_runtime_residency_acquire_storage(
          cache, &retirement, {1, requests, targets, 1, &private_range},
          &acquisition));
  EXPECT_EQ(loom_runtime_memory_pool_statistics(pool).peak_bytes, 0u);

  // Fill all but one page, then share that page across registrations.
  const loom_runtime_memory_range_t prefix = {first, 0, kSlabSize - page};
  IREE_ASSERT_OK(loom_runtime_residency_acquire_storage(
      cache, &retirement, {1, requests + 1, targets, 1, &prefix},
      &acquisition));
  IREE_ASSERT_OK(
      loom_runtime_test_storage_await(virtual_workspace, acquisition));
  IREE_ASSERT_OK(loom_runtime_residency_acquire_storage(
      cache, &retirement, {1, requests + 1, targets + 1, 0, nullptr},
      &acquisition));
  EXPECT_EQ(acquisition, nullptr);
  EXPECT_FALSE(loom_runtime_retirement_is_idle(&retirement));
  RoundTrip(buffers[0], 0, 0x12345678);
  RoundTrip(buffers[1], 0, 0x87654321);
  CheckRetained(buffers[0], 0, 0x12345678);
  EXPECT_EQ(loom_runtime_virtual_pool_source_protected_bytes(source), page);
  EXPECT_EQ(loom_runtime_memory_pool_statistics(pool).peak_bytes, kSlabSize);
  for (auto* buffer : buffers) {
    iree_hal_buffer_release(buffer);
  }
  loom_runtime_retirement_await(&retirement);
  EXPECT_EQ(loom_runtime_virtual_pool_source_protected_bytes(source), 0u);
}

TEST_F(PermanentStorageTest, RegistrationFitsEverySharedNativeResource) {
  // CPU storage also draws from RAM, but only the two GPU routes use the
  // smaller driver allowance. Substitute these facts on a real source.
  static const char domain = 0;
  static const iree_hal_memory_limit_id_t ram = {&domain, {1, 0}};
  static const iree_hal_memory_limit_t aperture = {{&domain, {2, 0}},
                                                   2 * kSlabSize};
  static const iree_hal_pool_allocation_limits_t gpu = {ram, 1, &aperture};
  static const iree_hal_pool_allocation_limits_t cpu = {ram, 0, nullptr};
  ASSERT_NO_FATAL_FAILURE(UseBacking(true, 0, nullptr, kSlabSize, 0, &gpu));
  ASSERT_NO_FATAL_FAILURE(CreateStorage());
  constexpr uint64_t kPage = 4096;
  constexpr uint64_t kRamBytes = 3 * kSlabSize + kPage;
  loom_runtime_allocation_source_t host = {
      .capacity = kRamBytes,
      .limits = &gpu,
  };
  loom_runtime_allocation_source_t peer = {
      .capacity = kRamBytes,
      .limits = &cpu,
      .next = &host,
  };
  IREE_ASSERT_OK(iree_hal_memory_budget_create(
      aperture.limit_bytes, nullptr, iree_allocator_system(), &host.budget));
  IREE_ASSERT_OK(iree_hal_memory_budget_create(
      kRamBytes, nullptr, iree_allocator_system(), &peer.budget));
  loom_runtime_allocation_group_t sources = {&peer};
  loom_runtime_memory_pool_register_source(pool, &sources);
  loom_runtime_allocation_request_t purchases[] = {
      {.source = &host, .cost = kSlabSize - kPage},
      {.source = &host, .cost = kPage},
  };
  const loom_runtime_memory_registration_t registration = {
      .group = &sources,
      .fresh = {IREE_ARRAYSIZE(purchases), purchases},
  };
  const auto request = iree_hal_make_pool_reservation_request(256, 256);
  auto acquire = [&](iree_hal_buffer_t** target) {
    loom_runtime_storage_acquisition_t* pending = nullptr;
    const loom_runtime_storage_batch_t batch = {
        .count = target ? 1u : 0u,
        .requests = &request,
        .targets = &target,
        .registration = &registration,
    };
    IREE_RETURN_IF_ERROR(loom_runtime_residency_acquire_storage(
        cache, &retirement, batch, &pending));
    return loom_runtime_test_storage_await(virtual_workspace, pending);
  };

  // Exercise fresh device backing, a hole in the same mapped parent, and
  // host storage alone. In each case a competitor can be one page short on
  // just the driver limit, just RAM, or fit exactly under both.
  iree_hal_buffer_t* roots[2] = {};
  iree_hal_buffer_t** targets[] = {&roots[0], &roots[1], nullptr};
  for (auto* target : targets) {
    const auto before = loom_runtime_memory_pool_statistics(pool);
    iree_hal_memory_credit_t held;
    ASSERT_TRUE(iree_hal_memory_budget_try_reserve(host.budget, kPage, &held));
    IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, acquire(target));
    for (const auto& purchase : purchases) {
      EXPECT_EQ(purchase.credit.budget, nullptr);
    }
    iree_hal_memory_credit_return(&held);
    ASSERT_TRUE(iree_hal_memory_budget_try_reserve(
        peer.budget, kSlabSize + 2 * kPage, &held));
    IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, acquire(target));
    for (const auto& purchase : purchases) {
      EXPECT_EQ(purchase.credit.budget, nullptr);
    }
    const auto refused = loom_runtime_memory_pool_statistics(pool);
    EXPECT_EQ(refused.reserved_bytes, before.reserved_bytes);
    EXPECT_EQ(refused.peak_bytes, before.peak_bytes);

    auto returned = iree_hal_memory_credit_split(&held, kPage);
    iree_hal_memory_credit_return(&returned);
    IREE_ASSERT_OK(acquire(target));
    EXPECT_EQ(loom_runtime_memory_pool_retained_bytes(pool), kSlabSize);
    for (auto& purchase : purchases) {
      EXPECT_EQ(purchase.credit.byte_length, purchase.cost);
      iree_hal_memory_credit_return(&purchase.credit);
    }
    iree_hal_memory_credit_return(&held);
  }
  RoundTrip(roots[0], 0, 0x12345678);
  RoundTrip(roots[1], 0, 0x87654321);
  CheckRetained(roots[0], 0, 0x12345678);
  iree_hal_buffer_release(roots[0]);
  iree_hal_buffer_release(roots[1]);
  loom_runtime_retirement_await(&retirement);
  iree_hal_memory_budget_release(peer.budget);
  iree_hal_memory_budget_release(host.budget);
}

class ColdStorageTest : public PermanentStorageTest,
                        public ::testing::WithParamInterface<uint64_t> {};

TEST_P(ColdStorageTest, PricesWeightsAfterStateTakesAnIdleParent) {
  // A simultaneous commitment would reuse the entire idle weight parent
  // and buy one state parent. Registration must place state first.
  const uint64_t state_size = GetParam();
  constexpr uint64_t kPage = 4096;
  static const char domain = 0;
  static const iree_hal_memory_limit_t limit = {{&domain, {1, 0}},
                                                2 * kSlabSize + kPage};
  static const iree_hal_pool_allocation_limits_t limits = {{}, 1, &limit};
  ASSERT_NO_FATAL_FAILURE(UseBacking(true, 0, nullptr, state_size, 0, &limits));
  ASSERT_NO_FATAL_FAILURE(CreateStorage());
  const auto bulk = loom_runtime_pool_weight_geometry(storage_owner);
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate(
      pool, bulk, kSlabSize, 256, &statistics[0], &first));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_commit(first, 0, kSlabSize));
  IREE_ASSERT_OK(Trim(first));
  EXPECT_EQ(loom_runtime_memory_pool_statistics(pool).cached_bytes, kSlabSize);

  loom_runtime_allocation_source_t host = {.limits = &limits};
  IREE_ASSERT_OK(iree_hal_memory_budget_create(
      limit.limit_bytes, nullptr, iree_allocator_system(), &host.budget));
  loom_runtime_allocation_group_t sources = {&host};
  loom_runtime_memory_pool_register_source(pool, &sources);
  loom_runtime_allocation_request_t purchase = {.source = &host, .cost = kPage};
  loom_runtime_memory_registration_t registration = {
      .group = &sources,
      .fresh = {1, &purchase},
      .weights = loom_runtime_virtual_buffer_missing_demand(first),
  };
  ASSERT_EQ(registration.weights.weight_bytes, kSlabSize);
  // If two cold domains need a small and a whole weight root, either order
  // may win. Require exactly the cheaper additional parent.
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate(pool, bulk, 256, 256,
                                                      &statistics[1], &second));
  auto mixed = registration;
  loom_runtime_memory_demand_add(
      &mixed.weights, loom_runtime_virtual_buffer_missing_demand(second));
  ASSERT_EQ(mixed.weights.packed_count, 1u);
  iree_hal_memory_credit_t held;
  ASSERT_TRUE(iree_hal_memory_budget_try_reserve(
      host.budget, kSlabSize - iree_min(kSlabSize, state_size) + kPage, &held));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      loom_runtime_memory_admit_registration(pool, 0, &mixed));
  EXPECT_EQ(purchase.credit.budget, nullptr);
  auto returned = iree_hal_memory_credit_split(&held, kPage);
  iree_hal_memory_credit_return(&returned);
  IREE_ASSERT_OK(loom_runtime_memory_admit_registration(pool, 0, &mixed));
  iree_hal_memory_credit_return(&purchase.credit);
  iree_hal_memory_credit_return(&held);

  const auto request = iree_hal_make_pool_reservation_request(256, 256);
  iree_hal_buffer_t* root = nullptr;
  auto* target = &root;
  auto acquire = [&]() {
    loom_runtime_storage_acquisition_t* pending = nullptr;
    IREE_RETURN_IF_ERROR(loom_runtime_residency_acquire_storage(
        cache, &retirement, {1, &request, &target, 0, nullptr, &registration},
        &pending));
    return loom_runtime_test_storage_await(virtual_workspace, pending);
  };
  ASSERT_TRUE(iree_hal_memory_budget_try_reserve(host.budget, kPage, &held));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, acquire());
  EXPECT_EQ(root, nullptr);
  EXPECT_EQ(purchase.credit.budget, nullptr);
  EXPECT_EQ(loom_runtime_memory_pool_statistics(pool).cached_bytes, kSlabSize);
  iree_hal_memory_credit_return(&held);
  if (root) {
    iree_hal_buffer_release(root);
    iree_hal_memory_credit_return(&purchase.credit);
    iree_hal_memory_budget_release(host.budget);
    return;
  }

  IREE_ASSERT_OK(acquire());
  EXPECT_EQ(purchase.credit.byte_length, kPage);
  EXPECT_EQ(loom_runtime_memory_pool_retained_bytes(pool), kSlabSize);
  EXPECT_EQ(statistics[0].committed_bytes, 0u);
  RoundTrip(root, 0, 55);
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_commit(first, 0, kSlabSize));
  EXPECT_EQ(loom_runtime_memory_pool_retained_bytes(pool), 2 * kSlabSize);
  RoundTrip(loom_runtime_virtual_buffer_handle(first), 0, 23);
  CheckRetained(root, 0, 55);
  iree_hal_buffer_release(root);
  loom_runtime_retirement_await(&retirement);
  iree_hal_memory_credit_return(&purchase.credit);
  iree_hal_memory_budget_release(host.budget);
}

INSTANTIATE_TEST_SUITE_P(StateSlabBytes, ColdStorageTest,
                         ::testing::Values(kMemoryTestSlabSize / 4,
                                           2 * kMemoryTestSlabSize));

TEST_F(PermanentStorageTest, WorkspacePromiseSurvivesRegistration) {
  ASSERT_NO_FATAL_FAILURE(UseBacking(false, kSlabSize, nullptr, kSlabSize));
  ASSERT_NO_FATAL_FAILURE(CreateStorage());
  loom_runtime_residency_t* consumer = nullptr;
  IREE_ASSERT_OK(loom_runtime_residency_allocate(
      cache, execution, 0, nullptr, iree_allocator_system(), &consumer));
  const auto scratch = iree_hal_make_pool_reservation_request(kSlabSize, 256);
  IREE_ASSERT_OK(loom_runtime_residency_prepare_invocation(
      consumer, {.scratch = scratch}));
  loom_runtime_residency_admission_t admission;
  IREE_ASSERT_OK(loom_runtime_residency_try_acquire(consumer, &admission));
  ASSERT_EQ(admission, LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED);

  iree_hal_buffer_t* root = nullptr;
  auto* target = &root;
  const auto request = iree_hal_make_pool_reservation_request(256, 256);
  loom_runtime_storage_acquisition_t* pending = nullptr;
  const auto impossible =
      iree_hal_make_pool_reservation_request(2 * kSlabSize, 256);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      loom_runtime_residency_acquire_storage(
          cache, &retirement, {1, &impossible, &target, 0, nullptr}, &pending));
  EXPECT_EQ(pending, nullptr);
  IREE_ASSERT_OK(loom_runtime_residency_acquire_storage(
      cache, &retirement, {1, &request, &target, 0, nullptr}, &pending));
  ASSERT_NE(pending, nullptr);
  EXPECT_EQ(root, nullptr);
  EXPECT_EQ(loom_runtime_memory_pool_statistics(pool).peak_bytes, 0u);

  iree_hal_buffer_t* active = nullptr;
  IREE_ASSERT_OK(
      loom_runtime_execution_alloca(execution, 1, &scratch, &active));
  RoundTrip(active, 0, 42);
  uint64_t completion = 0;
  IREE_ASSERT_OK(
      loom_runtime_execution_dealloca(execution, active, &completion));
  iree_hal_buffer_release(active);
  IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
  bool woken = false;
  loom_runtime_residency_cache_set_observer(
      cache, {[](void* self) { *static_cast<bool*>(self) = true; }, &woken});
  loom_runtime_residency_release(consumer);
  loom_runtime_residency_cache_set_observer(cache, {});
  EXPECT_TRUE(woken);
  loom_runtime_residency_free(consumer);

  IREE_ASSERT_OK(loom_runtime_test_storage_await(virtual_workspace, pending));
  RoundTrip(root, 0, 73);
  iree_hal_buffer_release(root);
  loom_runtime_retirement_await(&retirement);
}

TEST_F(PermanentStorageTest, CancelledPlacementProtectsHolesThroughMapping) {
  mapping_queue.Initialize(loom_runtime_device_transfer_queue(device));
  ASSERT_NO_FATAL_FAILURE(
      UseBacking(false, kSlabSize, &mapping_queue, kSlabSize));
  ASSERT_NO_FATAL_FAILURE(CreateStorage());
  const auto release_gate = [](iree_hal_semaphore_t* semaphore) {
    IREE_EXPECT_OK(iree_hal_semaphore_signal(semaphore, 1, nullptr));
    iree_hal_semaphore_release(semaphore);
  };
  iree_hal_semaphore_t* semaphore = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      loom_runtime_device_handle(device), IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &semaphore));
  std::unique_ptr<iree_hal_semaphore_t, decltype(release_gate)> gate(
      semaphore, release_gate);
  mapping_queue.observe_mappings = true;
  mapping_queue.gate_next_mapping = semaphore;
  const auto request = iree_hal_make_pool_reservation_request(256, 256);
  const loom_runtime_allocation_source_t* host = nullptr;
  IREE_ASSERT_OK(loom_runtime_device_host_storage(device, &host));
  const uint64_t before = iree_hal_memory_budget_charged(host->budget);
  loom_runtime_allocation_group_t sources = {host};
  loom_runtime_memory_pool_register_source(pool, &sources);
  loom_runtime_storage_load_t load = {};
  load.registration.group = &sources;
  iree_hal_buffer_t* host_buffer = nullptr;
  const loom_runtime_native_batch_t batch = {.source = host, .count = 1};
  IREE_ASSERT_OK(loom_runtime_native_acquisition_allocate(
      &batch, &retirement, {[](void*) { ADD_FAILURE(); }, nullptr},
      iree_allocator_system(), &load.native));
  loom_runtime_native_acquisition_set(load.native, 0, request, &host_buffer);
  IREE_ASSERT_OK(loom_runtime_native_acquisition_quote(
      load.native, &load.registration.fresh));
  iree_hal_buffer_t* buffers[3] = {};
  loom_runtime_storage_acquisition_t* pending[3] = {};
  for (size_t i = 0; i < IREE_ARRAYSIZE(pending); ++i) {
    auto* target = &buffers[i];
    IREE_ASSERT_OK(loom_runtime_residency_acquire_storage(
        cache, &retirement,
        {1, &request, &target, 0, nullptr, i ? nullptr : &load.registration},
        &pending[i]));
    EXPECT_NE(pending[i], nullptr);
    EXPECT_EQ(buffers[i], nullptr);
    if (!i) {
      mapping_queue.WaitForMappings(1);
    }
  }
  IREE_ASSERT_OK(loom_runtime_storage_acquisition_advance(&pending[2], true));
  EXPECT_EQ(pending[2], nullptr);
  // The cancelled registration owes a device completion, but a peer can
  // immediately spend its unsubmitted host credit.
  EXPECT_EQ(iree_hal_memory_budget_charged(host->budget),
            before + load.registration.fresh.values[0].cost);
  load.placement = pending[0];
  iree_status_t cancelled = iree_status_from_code(IREE_STATUS_CANCELLED);
  EXPECT_FALSE(loom_runtime_storage_load_advance(&load, &cancelled));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_CANCELLED, cancelled);
  EXPECT_NE(load.placement, nullptr);
  EXPECT_EQ(load.native, nullptr);
  EXPECT_EQ(host_buffer, nullptr);
  EXPECT_EQ(iree_hal_memory_budget_charged(host->budget), before);
  gate.reset();
  IREE_ASSERT_OK(
      loom_runtime_test_storage_await(virtual_workspace, load.placement));
  EXPECT_EQ(buffers[0], nullptr);
  EXPECT_TRUE(loom_runtime_retirement_is_idle(&retirement));
  IREE_ASSERT_OK(
      loom_runtime_test_storage_await(virtual_workspace, pending[1]));
  RoundTrip(buffers[1], 0, 0x12345678);
  EXPECT_EQ(loom_runtime_memory_pool_statistics(pool).peak_bytes, kSlabSize);
  iree_hal_buffer_release(buffers[1]);
  loom_runtime_retirement_await(&retirement);
}

TEST_F(PermanentStorageTest, MappingFailureReleasesUnpublishedStorage) {
  mapping_queue.Initialize(loom_runtime_device_transfer_queue(device));
  ASSERT_NO_FATAL_FAILURE(
      UseBacking(false, kSlabSize, &mapping_queue, kSlabSize));
  ASSERT_NO_FATAL_FAILURE(CreateStorage());
  mapping_queue.fail_next_map = true;
  const auto request = iree_hal_make_pool_reservation_request(256, 256);
  iree_hal_buffer_t* buffer = nullptr;
  auto* target = &buffer;
  loom_runtime_storage_acquisition_t* acquisition = nullptr;
  auto status = loom_runtime_residency_acquire_storage(
      cache, &retirement, {1, &request, &target, 0, nullptr}, &acquisition);
  if (iree_status_is_ok(status)) {
    status = loom_runtime_test_storage_await(virtual_workspace, acquisition);
  }
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, status);
  EXPECT_EQ(buffer, nullptr);
  EXPECT_TRUE(loom_runtime_retirement_is_idle(&retirement));
  iree_hal_pool_stats_t stats;
  iree_hal_pool_query_stats(source, &stats);
  EXPECT_EQ(stats.reservation_count, 0u);
}

TEST_F(DeviceMemoryTest, WorkspacePlanChargesIndivisibleReservations) {
  auto* owner = loom_runtime_pool_workspace(storage_owner);
  const uint64_t page =
      loom_runtime_pool_weight_geometry(storage_owner).minimum_size;
  // Three slightly larger than half-page reservations need three slabs
  // even though their aligned byte total would fit in two. The command's
  // scratch overlaps the complete queue transaction.
  const iree_hal_pool_reservation_request_t requests[] = {{page / 2 + 1, 16},
                                                          {page / 2 + 1, 16}};
  loom_runtime_workspace_plan_t plan = {
      .count = IREE_ARRAYSIZE(requests),
      .requests = requests,
      .output = &requests[1],
      .scratch = requests[0],
  };
  uint64_t invocation_bytes = 0, output_bytes = 0;
  IREE_ASSERT_OK(loom_runtime_workspace_prepare(owner, plan, &invocation_bytes,
                                                &output_bytes));
  EXPECT_EQ(
      loom_runtime_workspace_headroom(owner, invocation_bytes).minimum_bytes,
      3 * page);
  EXPECT_EQ(loom_runtime_workspace_headroom(owner, output_bytes).minimum_bytes,
            page);
  // A separate producer needing two of the same reservations has a
  // whole slab and a partial one. Its partial run is still indivisible.
  const uint64_t pair =
      loom_runtime_workspace_prepend(owner, output_bytes, output_bytes);
  EXPECT_EQ(loom_runtime_workspace_prepend(owner, pair, output_bytes),
            invocation_bytes);

  // Stronger alignment alone forces a separate native range. A regular
  // output can still pack with a later invocation after the producer leaves.
  const iree_hal_pool_reservation_request_t mixed[] = {{1, 512}, {1, 16}};
  plan = {
      .count = IREE_ARRAYSIZE(mixed),
      .requests = mixed,
      .output = &mixed[1],
  };
  IREE_ASSERT_OK(loom_runtime_workspace_prepare(owner, plan, &invocation_bytes,
                                                &output_bytes));
  EXPECT_EQ(invocation_bytes, page + 256);
  EXPECT_EQ(output_bytes, 256u);
  EXPECT_EQ(
      loom_runtime_workspace_headroom(owner, output_bytes * 2).minimum_bytes,
      page);
}

TEST_F(DeviceMemoryTest, StorageAndWorkspaceSharePackedPhysicalParents) {
  const auto geometry = loom_runtime_pool_state_geometry(storage_owner);
  const uint64_t page = geometry.minimum_size;
  auto* shared_workspace = loom_runtime_pool_workspace(storage_owner);
  EXPECT_EQ(loom_runtime_workspace_headroom(shared_workspace, 0).minimum_bytes,
            0u);
  EXPECT_EQ(
      loom_runtime_workspace_headroom(shared_workspace, 256).minimum_bytes,
      page);
  EXPECT_EQ(
      loom_runtime_workspace_headroom(shared_workspace, page + 1).minimum_bytes,
      2 * page);
  const auto storage_request = iree_hal_make_pool_reservation_request(256, 256);
  iree_hal_buffer_t* storage = nullptr;
  IREE_ASSERT_OK(loom_runtime_execution_alloca_from_pool(
      execution, loom_runtime_pool_storage(storage_owner), 1, &storage_request,
      &storage));
  std::unique_ptr<iree_hal_buffer_t, decltype(&iree_hal_buffer_release)>
      persistent(storage, iree_hal_buffer_release);
  RoundTrip(storage, 0, 0x12345678);

  // Separate logical sources share physical pages. Neither source rounds its
  // reservation to a physical parent, and workspace may outgrow one page.
  for (const uint64_t length : {3 * page + 1, 7 * page + 1}) {
    const auto request = iree_hal_make_pool_reservation_request(length, 256);
    IREE_ASSERT_OK(
        loom_runtime_execution_alloca(execution, 1, &request, &workspace));
    RoundTrip(workspace, page, 0x87654321);
    CheckRetained(storage, 0, 0x12345678);
    const auto active = loom_runtime_pool_statistics(storage_owner);
    EXPECT_EQ(active.storage.bytes_committed, page);
    EXPECT_EQ(active.workspace.bytes_committed,
              iree_device_align(length, page));
    EXPECT_EQ(active.retained.committed_bytes,
              iree_device_align(page + iree_device_align(length, page),
                                geometry.backing_size));

    uint64_t completion = 0;
    IREE_ASSERT_OK(
        loom_runtime_execution_dealloca(execution, workspace, &completion));
    iree_hal_buffer_release(workspace);
    workspace = nullptr;
    IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
    IREE_ASSERT_OK(loom_runtime_test_pool_trim_and_drain(storage_owner, 0));
    CheckRetained(storage, 0, 0x12345678);
    const auto trimmed = loom_runtime_pool_statistics(storage_owner);
    EXPECT_EQ(trimmed.workspace.bytes_committed, 0u);
    EXPECT_EQ(trimmed.retained.committed_bytes, geometry.backing_size);
    EXPECT_EQ(trimmed.retained.cached_bytes, geometry.backing_size - page);
  }

  uint64_t completion = 0;
  IREE_ASSERT_OK(
      loom_runtime_execution_dealloca(execution, storage, &completion));
  persistent.reset();
  IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
  IREE_ASSERT_OK(loom_runtime_test_pool_trim_and_drain(storage_owner, 0));
  EXPECT_EQ(
      loom_runtime_pool_statistics(storage_owner).retained.committed_bytes, 0u);
}

TEST_F(VirtualPoolTest,
       VirtualCommandPoolReusesRetainedSlabsAcrossTrimAndRegrowth) {
  ASSERT_NO_FATAL_FAILURE(UseDeferredBacking());
  const auto geometry = loom_runtime_pool_weight_geometry(storage_owner);
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate(
      pool, geometry, 2 * kSlabSize, 256, &statistics[0], &first));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate(
      pool, geometry, 2 * kSlabSize, 256, &statistics[1], &second));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate(
      pool, geometry, kSlabSize, 256, &statistics[2], &third));
  auto* const scratch_address = loom_runtime_virtual_buffer_handle(second);

  // Logical command allocation retains the virtual range, not its physical
  // slabs. The same TLSF instance survives every physical detach below.
  const iree_hal_tlsf_pool_options_t options = {
      .tlsf_options = {.alignment = 256},
  };
  iree_hal_pool_t* logical_handle = nullptr;
  IREE_ASSERT_OK(iree_hal_tlsf_pool_create_from_buffer(
      scratch_address, 0, IREE_HAL_WHOLE_BUFFER, &options,
      iree_allocator_system(), &logical_handle));
  const std::unique_ptr<iree_hal_pool_t, decltype(&iree_hal_pool_release)>
      logical(logical_handle, iree_hal_pool_release);

  IREE_ASSERT_OK(loom_runtime_virtual_buffer_commit(first, 0, 2 * kSlabSize));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_commit(third, 0, kSlabSize));
  ASSERT_NO_FATAL_FAILURE(
      RoundTrip(loom_runtime_virtual_buffer_handle(first), 0, 0x12345678));
  ASSERT_NO_FATAL_FAILURE(
      RoundTrip(loom_runtime_virtual_buffer_handle(third), 0, 0x87654321));
  iree_hal_pool_stats_t baseline;
  iree_hal_pool_query_stats(deferred_backing, &baseline);

  // Live retained data occupies the entire physical budget. Preparing scratch
  // cannot take its backing or impair the independently usable warm range.
  const loom_runtime_memory_range_t scratch = {second, 0, 2 * kSlabSize};
  bool admitted = true;
  IREE_ASSERT_OK(
      loom_runtime_memory_pool_try_commit(pool, 1, &scratch, &admitted));
  ASSERT_FALSE(admitted);
  ASSERT_NO_FATAL_FAILURE(
      CheckRetained(loom_runtime_virtual_buffer_handle(third), 0, 0x87654321));

  IREE_ASSERT_OK(Trim(first));
  IREE_ASSERT_OK(loom_runtime_memory_pool_await(pool));

  // Repeat actual queue allocation, device writes, downloads and deallocation
  // with differently sized command workspaces. Source slabs are prepared once;
  // neither warm execution nor cross-role reuse acquires another native slab.
  auto execute = [&] {
    const iree_hal_pool_reservation_request_t requests[] = {
        iree_hal_make_pool_reservation_request(3 * kSlabSize / 2, 256),
        iree_hal_make_pool_reservation_request(kSlabSize / 4, 256),
    };
    iree_hal_buffer_t* buffers[IREE_ARRAYSIZE(requests)] = {};
    IREE_ASSERT_OK(loom_runtime_execution_alloca_from_pool(
        execution, logical.get(), IREE_ARRAYSIZE(requests), requests, buffers));
    std::unique_ptr<iree_hal_buffer_t, decltype(&iree_hal_buffer_release)>
        first_buffer(buffers[0], iree_hal_buffer_release);
    std::unique_ptr<iree_hal_buffer_t, decltype(&iree_hal_buffer_release)>
        second_buffer(buffers[1], iree_hal_buffer_release);
    ASSERT_NO_FATAL_FAILURE(RoundTrip(buffers[0], kSlabSize - 128, 0xabcdef01));
    ASSERT_NO_FATAL_FAILURE(RoundTrip(buffers[1], 0, 0x10203040));
    uint64_t completion = 0;
    for (auto* buffer : buffers) {
      IREE_ASSERT_OK(
          loom_runtime_execution_dealloca(execution, buffer, &completion));
    }
    first_buffer.reset();
    second_buffer.reset();
    IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
    // Collect retired queue roots after joining their device uses.
    loom_runtime_workspace_statistics(
        loom_runtime_pool_workspace(storage_owner));
  };
  for (int cycle = 0; cycle < 2; ++cycle) {
    IREE_ASSERT_OK(
        loom_runtime_memory_pool_try_commit(pool, 1, &scratch, &admitted));
    ASSERT_TRUE(admitted);
    EXPECT_EQ(loom_runtime_virtual_buffer_handle(second), scratch_address);
    ASSERT_NO_FATAL_FAILURE(execute());
    ASSERT_NO_FATAL_FAILURE(execute());
    auto memory = loom_runtime_memory_pool_statistics(pool);
    EXPECT_EQ(memory.committed_bytes, 3 * kSlabSize);
    EXPECT_EQ(memory.peak_bytes, 3 * kSlabSize);

    IREE_ASSERT_OK(Trim(second));
    IREE_ASSERT_OK(loom_runtime_memory_pool_await(pool));
    IREE_ASSERT_OK(loom_runtime_virtual_buffer_commit(first, 0, 2 * kSlabSize));
    ASSERT_NO_FATAL_FAILURE(RoundTrip(loom_runtime_virtual_buffer_handle(first),
                                      kSlabSize, 0x11223344));
    ASSERT_NO_FATAL_FAILURE(CheckRetained(
        loom_runtime_virtual_buffer_handle(third), 0, 0x87654321));

    IREE_ASSERT_OK(Trim(first));
    IREE_ASSERT_OK(loom_runtime_memory_pool_await(pool));
    iree_hal_pool_stats_t reused;
    iree_hal_pool_query_stats(deferred_backing, &reused);
    EXPECT_EQ(reused.reserve_count, baseline.reserve_count);
  }

  // A true physical trim does not invalidate virtual addresses or TLSF reuse
  // history. Regrowth acquires only the two slabs the next invocation needs.

  IREE_ASSERT_OK(Trim(third));
  loom_runtime_memory_pool_trim(pool, 0);
  IREE_ASSERT_OK(loom_runtime_memory_pool_await(pool));
  EXPECT_EQ(loom_runtime_memory_pool_statistics(pool).committed_bytes, 0u);
  IREE_ASSERT_OK(
      loom_runtime_memory_pool_try_commit(pool, 1, &scratch, &admitted));
  ASSERT_TRUE(admitted);
  EXPECT_EQ(loom_runtime_virtual_buffer_handle(second), scratch_address);
  ASSERT_NO_FATAL_FAILURE(execute());
  iree_hal_pool_stats_t regrown;
  iree_hal_pool_query_stats(deferred_backing, &regrown);
  EXPECT_EQ(regrown.reserve_count, baseline.reserve_count + 2);
}

TEST_F(VirtualPoolTest, QueueDrivenVirtualBackingReusesRetainedSlabs) {
  ASSERT_NO_FATAL_FAILURE(UseDeferredBacking());
  const auto geometry = loom_runtime_pool_weight_geometry(storage_owner);
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate(
      pool, geometry, 2 * kSlabSize, 256, &statistics[0], &first));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_commit(first, 0, 2 * kSlabSize));
  ASSERT_NO_FATAL_FAILURE(
      RoundTrip(loom_runtime_virtual_buffer_handle(first), 0, 0x13579bdf));

  IREE_ASSERT_OK(Trim(first));
  iree_hal_pool_stats_t baseline;
  iree_hal_pool_query_stats(deferred_backing, &baseline);
  ASSERT_NO_FATAL_FAILURE(CreateVirtualPool(true));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION,
                        loom_runtime_virtual_pool_free(virtual_pool));
  const iree_hal_buffer_backing_facts_t* address_owner = nullptr;
  auto execute = [&] {
    // A dedicated logical extent still obtains two ordinary physical slabs.
    const auto request =
        iree_hal_make_pool_reservation_request(3 * kSlabSize / 2, 256);
    iree_hal_buffer_t* buffer = nullptr;
    IREE_ASSERT_OK(
        loom_runtime_execution_alloca(execution, 1, &request, &buffer));
    std::unique_ptr<iree_hal_buffer_t, decltype(&iree_hal_buffer_release)>
        allocation(buffer, iree_hal_buffer_release);
    ASSERT_NO_FATAL_FAILURE(RoundTrip(buffer, kSlabSize - 128, 0xabcdef01));
    const auto* backing = iree_hal_buffer_memory_view(buffer).backing;
    if (!address_owner) {
      address_owner = backing;
    }
    EXPECT_EQ(backing, address_owner);
    uint64_t completion = 0;
    IREE_ASSERT_OK(
        loom_runtime_execution_dealloca(execution, buffer, &completion));
    allocation.reset();
    IREE_ASSERT_OK(loom_runtime_execution_wait(execution, completion));
    IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
    while (true) {
      loom_runtime_workspace_statistics(virtual_workspace);
      iree_hal_pool_stats_t logical;
      iree_hal_pool_query_stats(logical_pool, &logical);
      if (!logical.reservation_count) {
        break;
      }
      std::this_thread::yield();
    }
  };
  ASSERT_NO_FATAL_FAILURE(execute());
  IREE_ASSERT_OK(
      loom_runtime_workspace_reserve(virtual_workspace, 8 * kSlabSize, 4096));
  iree_hal_pool_t* same_pool = nullptr;
  IREE_ASSERT_OK(
      loom_runtime_workspace_acquire_pool(virtual_workspace, &same_pool));
  EXPECT_EQ(same_pool, logical_pool);
  iree_hal_pool_release(same_pool);
  ASSERT_NO_FATAL_FAILURE(execute());
  iree_hal_pool_stats_t reused;
  iree_hal_pool_query_stats(deferred_backing, &reused);
  EXPECT_EQ(reused.reserve_count, baseline.reserve_count);
  EXPECT_EQ(loom_runtime_memory_pool_statistics(pool).committed_bytes,
            2 * kSlabSize);

  iree_hal_pool_trim(loom_runtime_virtual_pool_handle(virtual_pool),
                     IREE_HAL_POOL_TRIM_FLAG_ALL, 0);
  ASSERT_NO_FATAL_FAILURE(AwaitVirtualPool());
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_commit(first, 0, 2 * kSlabSize));
  ASSERT_NO_FATAL_FAILURE(
      RoundTrip(loom_runtime_virtual_buffer_handle(first), 0, 0x2468ace0));
  iree_hal_pool_query_stats(deferred_backing, &reused);
  EXPECT_EQ(reused.reserve_count, baseline.reserve_count);

  IREE_ASSERT_OK(Trim(first));
  loom_runtime_memory_pool_trim(pool, 0);
  IREE_ASSERT_OK(loom_runtime_memory_pool_await(pool));
  EXPECT_EQ(loom_runtime_memory_pool_statistics(pool).committed_bytes, 0u);
  ASSERT_NO_FATAL_FAILURE(execute());
  iree_hal_pool_query_stats(deferred_backing, &reused);
  EXPECT_EQ(reused.reserve_count, baseline.reserve_count + 2);
}

TEST_F(VirtualPoolTest, IndependentSourcesShareAdmissionButNotWorkspaceCredit) {
  ASSERT_NO_FATAL_FAILURE(UseDeferredBacking());
  ASSERT_NO_FATAL_FAILURE(CreateVirtualPool(true));
  iree_hal_pool_t* storage = nullptr;
  IREE_ASSERT_OK(
      loom_runtime_virtual_pool_create_source(virtual_pool, &storage));
  const iree_hal_tlsf_pool_options_t options = {
      .tlsf_options = {.range_length = kSlabSize, .alignment = 256},
  };
  iree_hal_pool_t* allocator = nullptr;
  IREE_ASSERT_OK(iree_hal_tlsf_pool_create(
      storage, &options, iree_allocator_system(), &allocator));
  std::unique_ptr<iree_hal_pool_t, decltype(&iree_hal_pool_release)>
      allocator_owner(allocator, iree_hal_pool_release);
  const iree_hal_pool_reservation_request_t small[] = {
      iree_hal_make_pool_reservation_request(256, 256),
      iree_hal_make_pool_reservation_request(512, 256),
  };
  iree_hal_buffer_t* buffers[2] = {};
  IREE_ASSERT_OK(loom_runtime_execution_alloca_from_pool(
      execution, allocator, IREE_ARRAYSIZE(small), small, buffers));
  std::unique_ptr<iree_hal_buffer_t, decltype(&iree_hal_buffer_release)>
      first_owner(buffers[0], iree_hal_buffer_release),
      second_owner(buffers[1], iree_hal_buffer_release);
  ASSERT_NO_FATAL_FAILURE(RoundTrip(buffers[0], 0, 0x13579bdf));
  ASSERT_NO_FATAL_FAILURE(RoundTrip(buffers[1], 0, 0x2468ace0));
  EXPECT_EQ(loom_runtime_memory_pool_live_bytes(pool), kSlabSize);
  EXPECT_EQ(
      loom_runtime_virtual_pool_source_memory_usage(storage).committed_bytes,
      kSlabSize);
  EXPECT_EQ(loom_runtime_virtual_pool_source_protected_bytes(storage),
            kSlabSize);
  EXPECT_EQ(
      loom_runtime_workspace_memory_usage(virtual_workspace).committed_bytes,
      0u);

  const auto request =
      iree_hal_make_pool_reservation_request(2 * kSlabSize, 256);
  IREE_ASSERT_OK(
      loom_runtime_execution_alloca(execution, 1, &request, &workspace));
  ASSERT_NO_FATAL_FAILURE(RoundTrip(workspace, kSlabSize, 0x31415926));
  EXPECT_EQ(loom_runtime_memory_pool_live_bytes(pool), 3 * kSlabSize);
  EXPECT_EQ(
      loom_runtime_workspace_memory_usage(virtual_workspace).committed_bytes,
      2 * kSlabSize);
  loom_runtime_memory_admission_t admission;
  IREE_ASSERT_OK(loom_runtime_memory_pool_prepare(
      pool, {.weight_bytes = kSlabSize}, &admission));
  EXPECT_EQ(admission, LOOM_RUNTIME_MEMORY_ADMISSION_CAPACITY);

  // A source-local trim never releases another source's live storage.
  uint64_t completion = 0;
  IREE_ASSERT_OK(
      loom_runtime_execution_dealloca(execution, workspace, &completion));
  iree_hal_buffer_release(workspace);
  workspace = nullptr;
  IREE_ASSERT_OK(loom_runtime_execution_drain(execution));
  IREE_ASSERT_OK(loom_runtime_test_workspace_await_idle(virtual_workspace));
  ASSERT_NO_FATAL_FAILURE(AwaitVirtualPool());
  EXPECT_EQ(
      loom_runtime_workspace_memory_usage(virtual_workspace).committed_bytes,
      0u);
  EXPECT_EQ(
      loom_runtime_virtual_pool_source_memory_usage(storage).committed_bytes,
      kSlabSize);
  ASSERT_NO_FATAL_FAILURE(CheckRetained(buffers[0], 0, 0x13579bdf));
  ASSERT_NO_FATAL_FAILURE(CheckRetained(buffers[1], 0, 0x2468ace0));

  first_owner.reset();
  second_owner.reset();
  IREE_ASSERT_OK(loom_runtime_test_workspace_await_idle(virtual_workspace));
  IREE_ASSERT_OK(loom_runtime_virtual_pool_reclaim(virtual_pool));
  ASSERT_NO_FATAL_FAILURE(AwaitVirtualPool());
  EXPECT_EQ(
      loom_runtime_virtual_pool_source_memory_usage(storage).committed_bytes,
      0u);
  EXPECT_EQ(loom_runtime_virtual_pool_source_protected_bytes(storage), 0u);
  EXPECT_EQ(loom_runtime_memory_pool_live_bytes(pool), 0u);
}

TEST_F(VirtualPoolTest, VirtualBackingBatchDenialPreservesWarmPrefix) {
  ASSERT_NO_FATAL_FAILURE(UseDeferredBacking());
  ASSERT_NO_FATAL_FAILURE(CreateVirtualPool());
  auto* source = loom_runtime_virtual_pool_handle(virtual_pool);
  struct Completion {
    // Number of accepted callbacks, including inline warm completion.
    size_t count = 0;
    // Capacity outcome from the most recent completion.
    iree_hal_pool_acquire_result_t result = IREE_HAL_POOL_ACQUIRE_EXHAUSTED;
    // Owned failure, consumed by the test after completion.
    iree_status_t status = iree_ok_status();
  } completion;
  const iree_hal_pool_acquire_callback_t callback = {
      .fn =
          [](void* user_data, iree_status_t status,
             iree_hal_pool_acquire_result_t result) {
            auto* completion = static_cast<Completion*>(user_data);
            ++completion->count;
            completion->result = result;
            completion->status = status;
          },
      .user_data = &completion,
  };
  const iree_hal_pool_reservation_request_t requests[] = {
      iree_hal_make_pool_reservation_request(2 * kSlabSize, 256),
      iree_hal_make_pool_reservation_request(2 * kSlabSize, 256),
  };
  iree_hal_pool_reservation_t reservations[2] = {};
  iree_hal_pool_acquire_info_t infos[2] = {};
  deferred_backing->defer = true;
  IREE_ASSERT_OK(iree_hal_pool_acquire_reservations(
      source, 1, requests, nullptr, callback, IREE_HAL_POOL_RESERVE_FLAG_NONE,
      reservations, infos));
  IREE_ASSERT_OK(loom_runtime_virtual_pool_advance(virtual_pool));
  deferred_backing->WaitForAcquisition();
  EXPECT_EQ(completion.count, 0u);
  EXPECT_EQ(loom_runtime_virtual_pool_source_memory_usage(source).pending_bytes,
            2 * kSlabSize);
  EXPECT_EQ(loom_runtime_virtual_pool_source_protected_bytes(source),
            2 * kSlabSize);
  deferred_backing->ResumeAcquisitions();
  ASSERT_NO_FATAL_FAILURE(AwaitVirtualPool());
  IREE_ASSERT_OK(completion.status);
  EXPECT_EQ(loom_runtime_virtual_pool_source_protected_bytes(source),
            2 * kSlabSize);
  const auto original = reservations[0];
  iree_hal_pool_reservation_view_t view;
  ASSERT_TRUE(
      iree_hal_pool_query_reservation_views(source, 1, reservations, &view));
  ASSERT_NO_FATAL_FAILURE(RoundTrip(view.buffer, 0, 0x12345678));
  iree_hal_pool_release_reservations(source, 1, reservations,
                                     infos[0].reuse_frontier);
  EXPECT_EQ(loom_runtime_virtual_pool_source_protected_bytes(source), 0u);

  // The warm first range must roll back when the complete four-slab request
  // cannot fit the three-slab budget. Caller output slots stay untouched.
  reservations[0].block_handle = 17;
  reservations[1].block_handle = 29;
  IREE_ASSERT_OK(iree_hal_pool_acquire_reservations(
      source, 2, requests, nullptr, callback, IREE_HAL_POOL_RESERVE_FLAG_NONE,
      reservations, infos));
  // The warm prefix is protected before publication even though no logical
  // reservation or new physical commitment describes that ownership yet.
  iree_hal_pool_stats_t unpublished;
  iree_hal_pool_query_stats(source, &unpublished);
  EXPECT_EQ(unpublished.bytes_reserved, 0u);
  EXPECT_EQ(loom_runtime_virtual_pool_source_memory_usage(source).pending_bytes,
            0u);
  EXPECT_EQ(loom_runtime_virtual_pool_source_protected_bytes(source),
            2 * kSlabSize);
  ASSERT_NO_FATAL_FAILURE(AwaitVirtualPool());
  IREE_ASSERT_OK(completion.status);
  EXPECT_EQ(completion.result, IREE_HAL_POOL_ACQUIRE_OVER_BUDGET);
  EXPECT_EQ(reservations[0].block_handle, 17u);
  EXPECT_EQ(reservations[1].block_handle, 29u);
  EXPECT_EQ(loom_runtime_memory_pool_statistics(pool).committed_bytes,
            2 * kSlabSize);
  EXPECT_EQ(loom_runtime_virtual_pool_source_protected_bytes(source), 0u);

  IREE_ASSERT_OK(iree_hal_pool_acquire_reservations(
      source, 1, requests, nullptr, callback, IREE_HAL_POOL_RESERVE_FLAG_NONE,
      reservations, infos));
  // No owner pass is needed for a warm hit after rollback.
  EXPECT_EQ(completion.count, 3u);
  IREE_ASSERT_OK(completion.status);
  EXPECT_EQ(reservations[0].block_handle, original.block_handle);
  EXPECT_EQ(loom_runtime_virtual_pool_source_protected_bytes(source),
            2 * kSlabSize);
  ASSERT_TRUE(
      iree_hal_pool_query_reservation_views(source, 1, reservations, &view));
  ASSERT_NO_FATAL_FAILURE(CheckRetained(view.buffer, 0, 0x12345678));
  iree_hal_buffer_t* owned = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_materialize_reservations(
      source, 1, requests, reservations,
      IREE_HAL_POOL_MATERIALIZE_FLAG_TRANSFER_RESERVATION_OWNERSHIP, &owned));
  iree_hal_buffer_release(owned);
  iree_hal_pool_stats_t statistics;
  iree_hal_pool_query_stats(source, &statistics);
  EXPECT_EQ(statistics.reservation_count, 0u);
  EXPECT_EQ(loom_runtime_virtual_pool_source_protected_bytes(source), 0u);
}

TEST_F(VirtualPoolTest, VirtualBackingReusesStatePagesWithoutNativeReturn) {
  ASSERT_NO_FATAL_FAILURE(
      UseDeferredBacking(3 * kSlabSize, nullptr, /*distinct_classes=*/true));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate(
      pool, loom_runtime_pool_state_geometry(storage_owner), 3 * kSlabSize, 256,
      &statistics[0], &first));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_commit(first, 0, 3 * kSlabSize));
  ASSERT_NO_FATAL_FAILURE(
      RoundTrip(loom_runtime_virtual_buffer_handle(first), 0, 0x12345678));

  IREE_ASSERT_OK(Trim(first, kSlabSize));
  IREE_ASSERT_OK(loom_runtime_memory_pool_await(pool));
  ASSERT_NO_FATAL_FAILURE(CreateVirtualPool());
  auto* source = loom_runtime_virtual_pool_handle(virtual_pool);
  struct Completion {
    // Owner-side acquisition callback count.
    size_t count = 0;
    // Owned terminal status, consumed after acquisition.
    iree_status_t status = iree_ok_status();
    // Capacity outcome published alongside status.
    iree_hal_pool_acquire_result_t result = IREE_HAL_POOL_ACQUIRE_EXHAUSTED;
  } completion;
  const iree_hal_pool_acquire_callback_t callback = {
      .fn =
          [](void* user_data, iree_status_t status,
             iree_hal_pool_acquire_result_t result) {
            auto* completion = static_cast<Completion*>(user_data);
            ++completion->count;
            completion->status = status;
            completion->result = result;
          },
      .user_data = &completion,
  };
  const auto request =
      iree_hal_make_pool_reservation_request(2 * kSlabSize, 256);
  iree_hal_pool_reservation_t reservation = {};
  iree_hal_pool_acquire_info_t info = {};
  iree_hal_pool_stats_t before;
  iree_hal_pool_query_stats(deferred_backing, &before);
  deferred_backing->reject_next_acquisition = true;
  IREE_ASSERT_OK(iree_hal_pool_acquire_reservations(
      source, 1, &request, nullptr, callback, IREE_HAL_POOL_RESERVE_FLAG_NONE,
      &reservation, &info));
  IREE_ASSERT_OK(loom_runtime_virtual_pool_advance(virtual_pool));
  EXPECT_EQ(deferred_backing->PendingReturnCount(), 0u);
  ASSERT_NO_FATAL_FAILURE(
      CheckRetained(loom_runtime_virtual_buffer_handle(first), 0, 0x12345678));
  ASSERT_NO_FATAL_FAILURE(AwaitVirtualPool());
  ASSERT_EQ(completion.count, 1u);
  IREE_ASSERT_OK(completion.status);
  ASSERT_EQ(completion.result, IREE_HAL_POOL_ACQUIRE_OK_FRESH);
  iree_hal_pool_stats_t after;
  iree_hal_pool_query_stats(deferred_backing, &after);
  EXPECT_EQ(after.reserve_count, before.reserve_count);
  EXPECT_TRUE(deferred_backing->reject_next_acquisition);
  deferred_backing->reject_next_acquisition = false;
  iree_hal_buffer_t* buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_materialize_reservations(
      source, 1, &request, &reservation,
      IREE_HAL_POOL_MATERIALIZE_FLAG_TRANSFER_RESERVATION_OWNERSHIP, &buffer));
  ASSERT_NO_FATAL_FAILURE(RoundTrip(buffer, kSlabSize, 0x87654321));
  iree_hal_buffer_release(buffer);
}

TEST_F(VirtualPoolTest,
       VirtualBackingMappingFailureCompletesWithoutPublishingViews) {
  mapping_queue.Initialize(loom_runtime_device_transfer_queue(device));
  ASSERT_NO_FATAL_FAILURE(UseDeferredBacking(3 * kSlabSize, &mapping_queue));
  ASSERT_NO_FATAL_FAILURE(CreateVirtualPool());
  iree_hal_pool_t* failing_source = nullptr;
  IREE_ASSERT_OK(
      loom_runtime_virtual_pool_create_source(virtual_pool, &failing_source));
  struct Completion {
    // Accepted transaction has delivered its one terminal callback.
    bool complete = false;
    // Owned failure delivered independently of physical cleanup.
    iree_status_t status = iree_ok_status();
  } completion;
  const iree_hal_pool_acquire_callback_t callback = {
      .fn =
          [](void* user_data, iree_status_t status,
             iree_hal_pool_acquire_result_t result) {
            auto* completion = static_cast<Completion*>(user_data);
            completion->complete = true;
            completion->status = status;
          },
      .user_data = &completion,
  };
  const auto request = iree_hal_make_pool_reservation_request(kSlabSize, 256);
  auto* source = loom_runtime_virtual_pool_handle(virtual_pool);
  iree_hal_pool_reservation_t warm = {};
  iree_hal_pool_acquire_info_t warm_info = {};
  IREE_ASSERT_OK(iree_hal_pool_acquire_reservations(
      source, 1, &request, nullptr, callback, IREE_HAL_POOL_RESERVE_FLAG_NONE,
      &warm, &warm_info));
  ASSERT_NO_FATAL_FAILURE(AwaitVirtualPool());
  ASSERT_TRUE(completion.complete);
  IREE_ASSERT_OK(completion.status);
  iree_hal_buffer_t* buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_materialize_reservations(
      source, 1, &request, &warm,
      IREE_HAL_POOL_MATERIALIZE_FLAG_TRANSFER_RESERVATION_OWNERSHIP, &buffer));
  std::unique_ptr<iree_hal_buffer_t, decltype(&iree_hal_buffer_release)>
      buffer_owner(buffer, iree_hal_buffer_release);
  ASSERT_NO_FATAL_FAILURE(RoundTrip(buffer, 0, 0x12345678));

  completion = {};
  mapping_queue.fail_next_map = true;
  iree_hal_pool_reservation_t reservation = {.block_handle = 17};
  iree_hal_pool_acquire_info_t info = {};
  IREE_ASSERT_OK(iree_hal_pool_acquire_reservations(
      failing_source, 1, &request, nullptr, callback,
      IREE_HAL_POOL_RESERVE_FLAG_NONE, &reservation, &info));
  ASSERT_NO_FATAL_FAILURE(AwaitVirtualPool());
  ASSERT_TRUE(completion.complete);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, completion.status);
  EXPECT_EQ(reservation.block_handle, 17u);
  // Failure in a second source neither publishes its view nor releases the
  // first source's contents. The failed range also retains its backing until
  // checked outer cleanup establishes that it can be reused.
  EXPECT_EQ(loom_runtime_memory_pool_statistics(pool).committed_bytes,
            2 * kSlabSize);
  EXPECT_EQ(
      loom_runtime_virtual_pool_source_memory_usage(source).committed_bytes,
      kSlabSize);
  EXPECT_EQ(loom_runtime_virtual_pool_source_protected_bytes(source),
            kSlabSize);
  EXPECT_EQ(loom_runtime_virtual_pool_source_protected_bytes(failing_source),
            kSlabSize);
  ASSERT_NO_FATAL_FAILURE(CheckRetained(buffer, 0, 0x12345678));
}

TEST_F(VirtualPoolTest, VirtualBackingTrimWaitsForActualHistoryCompletion) {
  ASSERT_NO_FATAL_FAILURE(CreateVirtualPool(/*with_workspace=*/true));
  auto* source = loom_runtime_virtual_pool_handle(virtual_pool);
  struct Completion {
    // Accepted acquisitions deliver their terminal result on the owner.
    size_t count = 0;
    // Owned status consumed immediately after each completed acquisition.
    iree_status_t status = iree_ok_status();
  } completion;
  const iree_hal_pool_acquire_callback_t callback = {
      .fn =
          [](void* user_data, iree_status_t status,
             iree_hal_pool_acquire_result_t result) {
            auto* completion = static_cast<Completion*>(user_data);
            ++completion->count;
            completion->status = status;
          },
      .user_data = &completion,
  };
  const auto request = iree_hal_make_pool_reservation_request(kSlabSize, 256);
  iree_hal_pool_reservation_t reservation = {};
  iree_hal_pool_acquire_info_t info = {};
  IREE_ASSERT_OK(iree_hal_pool_acquire_reservations(
      source, 1, &request, nullptr, callback, IREE_HAL_POOL_RESERVE_FLAG_NONE,
      &reservation, &info));
  ASSERT_NO_FATAL_FAILURE(AwaitVirtualPool());
  IREE_ASSERT_OK(completion.status);
  iree_hal_pool_reservation_view_t view;
  ASSERT_TRUE(
      iree_hal_pool_query_reservation_views(source, 1, &reservation, &view));
  ASSERT_NO_FATAL_FAILURE(RoundTrip(view.buffer, 0, 0x23571113));

  // An unpublished immutable join supplies a real pending completion point
  // without registering a colliding native queue axis or creating a thread.
  iree_async_frontier_timeline_t* timeline = nullptr;
  IREE_ASSERT_OK(iree_async_frontier_tracker_acquire_timeline(
      source->frontier_tracker, &timeline));
  std::unique_ptr<iree_async_frontier_timeline_t,
                  decltype(&iree_async_frontier_timeline_release)>
      timeline_owner(timeline, iree_async_frontier_timeline_release);
  iree_async_frontier_join_t* join = nullptr;
  IREE_ASSERT_OK(iree_async_frontier_join_allocate(timeline, &join));
  const auto point = iree_async_frontier_join_begin(join);
  std::unique_ptr<iree_async_frontier_join_t,
                  decltype(&iree_async_frontier_join_publish)>
      completion_gate(join, iree_async_frontier_join_publish);
  IREE_ASYNC_FIXED_FRONTIER_TYPE(Frontier, 1);
  const Frontier history = {.entry_count = 1, .entries = {point}};
  const auto* frontier = iree_async_fixed_frontier_as_const_frontier(&history);
  iree_hal_pool_release_reservations(source, 1, &reservation, frontier);
  IREE_ASSERT_OK(iree_hal_pool_acquire_reservations(
      source, 1, &request, frontier, callback, IREE_HAL_POOL_RESERVE_FLAG_NONE,
      &reservation, &info));
  EXPECT_EQ(completion.count, 2u);
  IREE_ASSERT_OK(completion.status);
  EXPECT_EQ(info.result, IREE_HAL_POOL_ACQUIRE_OK);
  // Dominance licenses ordered logical reuse, not physical detach.
  iree_hal_pool_release_reservations(source, 1, &reservation,
                                     info.reuse_frontier);
  EXPECT_EQ(loom_runtime_virtual_pool_source_protected_bytes(source), 0u);
  iree_hal_pool_trim(source, IREE_HAL_POOL_TRIM_FLAG_ALL, 0);
  IREE_ASSERT_OK(loom_runtime_virtual_pool_advance(virtual_pool));
  EXPECT_TRUE(loom_runtime_virtual_pool_is_pending(virtual_pool));
  EXPECT_EQ(loom_runtime_memory_pool_statistics(pool).committed_bytes,
            kSlabSize);
  EXPECT_EQ(loom_runtime_virtual_pool_source_protected_bytes(source),
            kSlabSize);
  ASSERT_NO_FATAL_FAILURE(CheckRetained(view.buffer, 0, 0x23571113));

  std::atomic<size_t> wakes{0};
  const loom_runtime_wake_callback_t wake = {
      [](void* self) { static_cast<std::atomic<size_t>*>(self)->fetch_add(1); },
      &wakes};
  loom_runtime_virtual_pool_set_observer(virtual_pool, wake);
  const auto detach_observer = [](loom_runtime_virtual_pool_t* pool) {
    loom_runtime_virtual_pool_set_observer(pool, {});
  };
  const std::unique_ptr<loom_runtime_virtual_pool_t, decltype(detach_observer)>
      observer(virtual_pool, detach_observer);
  // Physical admission retries run on the owner that also drives reclamation.
  // Unchanged pressure cannot schedule that owner again while history waits.
  for (int attempt = 0; attempt < 3; ++attempt) {
    iree_device_size_t retained = 0;
    IREE_ASSERT_OK(loom_runtime_workspace_trim(virtual_workspace, &retained));
    EXPECT_TRUE(loom_runtime_virtual_pool_is_reclaiming(virtual_pool));
    EXPECT_EQ(wakes.load(), 0u);
  }
  completion_gate.reset();
  EXPECT_GT(wakes.load(), 0u);
  timeline_owner.reset();
  ASSERT_NO_FATAL_FAILURE(AwaitVirtualPool());
  iree_hal_pool_stats_t detached;
  iree_hal_pool_query_stats(source, &detached);
  EXPECT_EQ(detached.bytes_committed, 0u);
  EXPECT_EQ(loom_runtime_virtual_pool_source_protected_bytes(source), 0u);
  // The common cache still owns the physical slab, available to any role.
  EXPECT_EQ(loom_runtime_memory_pool_statistics(pool).cached_bytes, kSlabSize);

  // A completed empty trim must be quiet too. Reinstall after the outer wait
  // relinquishes its temporary observer.
  wakes.store(0);
  loom_runtime_virtual_pool_set_observer(virtual_pool, wake);
  iree_device_size_t retained = 0;
  IREE_ASSERT_OK(loom_runtime_workspace_trim(virtual_workspace, &retained));
  EXPECT_FALSE(loom_runtime_virtual_pool_is_reclaiming(virtual_pool));
  EXPECT_EQ(wakes.load(), 0u);
}

}  // namespace
