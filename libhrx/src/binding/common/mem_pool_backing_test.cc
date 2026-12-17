// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#include "libhrx/src/libhrx/mem_pool_backing.h"

#include <array>
#include <cstdlib>
#include <memory>
#include <thread>
#include <vector>

#include "common/hrx_bridge.h"
#include "common/mem_pool.h"
#include "common/queue_pool.h"
#include "iree/hal/memory/slab_cache.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "libhrx/src/libhrx/buffer.h"
#include "libhrx/src/libhrx/device.h"

namespace {

using MemPool = std::unique_ptr<iree_hal_streaming_mem_pool_t,
                                decltype(&iree_hal_streaming_mem_pool_release)>;
using Buffer = std::unique_ptr<hrx_buffer_s, decltype(&hrx_buffer_release)>;

class MemPoolBackingTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    hrx_runtime_t runtime = nullptr;
    IREE_ASSERT_OK(HRX_CALL(
        hrx_runtime_create(nullptr, hrx_host_allocator_system(), &runtime)));
    const char* uri = std::getenv("HRX_TEST_DEVICE_URI");
    const hrx_device_create_params_t params = {.uri = uri ? uri : "task://"};
    hrx_status_t status = hrx_device_group_create(runtime, 1, &params, &group_);
    hrx_runtime_release(runtime);
    IREE_ASSERT_OK(HRX_CALL(status));
    device_ = hrx_device_group_get_device(group_, 0);
  }

  static void TearDownTestSuite() {
    hrx_device_group_release(group_);
    group_ = nullptr;
    device_ = nullptr;
  }

  void TearDown() override {
    // Each case owns a fresh compatibility cache; native execution devices stay
    // alive across the suite. All case-local pools and buffers have retired.
    hrx_mem_pool_backing_deinitialize(&device_->mem_pool_backing);
    hrx_mem_pool_backing_initialize(&device_->mem_pool_backing);
  }

  // One selected device lifetime shared by all cache-isolation cases.
  inline static hrx_device_group_t group_ = nullptr;

  MemPool CreatePool(size_t max_size = 0) {
    iree_hal_streaming_mem_pool_props_t properties = {.max_size = max_size};
    iree_hal_streaming_mem_pool_t* pool = nullptr;
    IREE_EXPECT_OK(
        iree_hal_streaming_mem_pool_create(device_, &properties, &pool));
    return MemPool(pool, iree_hal_streaming_mem_pool_release);
  }

  Buffer Allocate(iree_hal_streaming_mem_pool_t* pool, size_t length = 1024) {
    hrx_buffer_t buffer = nullptr;
    IREE_EXPECT_OK(
        iree_hal_streaming_mem_pool_allocate_buffer(pool, length, &buffer));
    return Buffer(buffer, hrx_buffer_release);
  }

  void WriteAndCheck(hrx_buffer_t buffer, uint8_t pattern) {
    std::array<uint8_t, 1024> input;
    input.fill(pattern);
    IREE_ASSERT_OK(HRX_CALL(
        hrx_synchronous_h2d_linear(hrx_device_get_queue(device_, 0, 0),
                                   input.data(), buffer, 0, input.size())));
    Check(buffer, pattern);
  }

  void Check(hrx_buffer_t buffer, uint8_t pattern) {
    std::array<uint8_t, 1024> output = {};
    IREE_ASSERT_OK(HRX_CALL(
        hrx_synchronous_d2h_linear(hrx_device_get_queue(device_, 0, 0), buffer,
                                   0, output.data(), output.size())));
    std::array<uint8_t, 1024> expected;
    expected.fill(pattern);
    size_t mismatch_count = 0;
    size_t zero_count = 0;
    for (uint8_t value : output) {
      mismatch_count += value != pattern;
      zero_count += value == 0;
    }
    EXPECT_EQ(output, expected) << "mismatched bytes: " << mismatch_count
                                << ", zero bytes: " << zero_count;
  }

  iree_hal_pool_stats_t BackingStats() {
    iree_hal_pool_stats_t stats = {};
    iree_hal_pool_query_stats(device_->mem_pool_backing.cache, &stats);
    return stats;
  }

  uint64_t ReservedBytes(iree_hal_streaming_mem_pool_t* pool) {
    uint64_t bytes = 0;
    IREE_EXPECT_OK(iree_hal_streaming_mem_pool_get_attribute(
        pool, IREE_HAL_STREAMING_MEM_POOL_ATTR_RESERVED_MEM_CURRENT, &bytes));
    return bytes;
  }

  void SetThreshold(iree_hal_streaming_mem_pool_t* pool, uint64_t bytes) {
    IREE_ASSERT_OK(iree_hal_streaming_mem_pool_set_attribute(
        pool, IREE_HAL_STREAMING_MEM_POOL_ATTR_RELEASE_THRESHOLD, bytes));
  }

  void Trim(iree_hal_streaming_mem_pool_t* pool, size_t bytes = 0) {
    IREE_ASSERT_OK(iree_hal_streaming_mem_pool_trim(pool, bytes));
  }

  // Borrowed execution device; each case separately owns its pool state.
  inline static hrx_device_t device_ = nullptr;
};

TEST_F(MemPoolBackingTest, CopyEngineRequiresGrantsOnBothOperands) {
  auto ordinary_pool = CreatePool();
  ASSERT_NE(nullptr, ordinary_pool);
  auto ordinary = Allocate(ordinary_pool.get());
  ASSERT_NE(nullptr, ordinary);

  // The second pool grants transfers only to the primary queue family.
  const iree_hal_pool_family_access_t primary = {
      .family = iree_hal_device_queue_family(device_->hal_device, 0),
      .usage = IREE_HAL_BUFFER_USAGE_TRANSFER,
  };
  const iree_hal_pool_scope_t scope = {.family_count = 1, .families = &primary};
  iree_hal_slab_pool_options_t options;
  iree_hal_slab_pool_options_initialize(&options);
  iree_hal_pool_t* pool = nullptr;
  IREE_ASSERT_OK(iree_hal_slab_pool_create(device_->hal_device_group, scope,
                                           &options, iree_allocator_system(),
                                           &pool));
  std::unique_ptr<iree_hal_pool_t, decltype(&iree_hal_pool_release)> pool_owner(
      pool, iree_hal_pool_release);
  iree_hal_buffer_t* restricted = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      pool, iree_hal_make_pool_reservation_request(1024, 0),
      iree_infinite_timeout(), &restricted));
  std::unique_ptr<iree_hal_buffer_t, decltype(&iree_hal_buffer_release)>
      buffer_owner(restricted, iree_hal_buffer_release);

  iree_hal_streaming_queue_pool_t* queues = nullptr;
  iree_hal_streaming_queue_lease_t lease = IREE_HAL_STREAMING_QUEUE_LEASE_EMPTY;
  IREE_ASSERT_OK(iree_hal_streaming_queue_pool_create(
      device_, 0, iree_allocator_system(), &queues));
  iree_status_t status =
      iree_hal_streaming_queue_pool_acquire(queues, nullptr, nullptr, &lease);
  iree_hal_streaming_queue_pool_release(queues);
  IREE_ASSERT_OK(status);
  hrx_stream_queue_selection_t selection;
  for (bool warm : {false, true}) {
    SCOPED_TRACE(warm);
    if (warm) {
      IREE_EXPECT_OK(iree_hal_streaming_queue_lease_prefer_transfer(
          &lease, nullptr, ordinary->hal_buffer, &selection));
    }
    IREE_EXPECT_OK(iree_hal_streaming_queue_lease_prefer_transfer(
        &lease, restricted, ordinary->hal_buffer, &selection));
    EXPECT_EQ(HRX_STREAM_QUEUE_FOLLOW, selection.mode);
    IREE_EXPECT_OK(iree_hal_streaming_queue_lease_prefer_transfer(
        &lease, ordinary->hal_buffer, restricted, &selection));
    EXPECT_EQ(HRX_STREAM_QUEUE_FOLLOW, selection.mode);
  }
  iree_hal_streaming_queue_lease_release(&lease);
}

TEST_F(MemPoolBackingTest, LivePoolsReuseBackingAndKeepIndependentAccounting) {
  auto first = CreatePool();
  auto second = CreatePool();
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  EXPECT_EQ(device_->mem_pool_backing.cache, nullptr);

  auto buffer = Allocate(first.get());
  ASSERT_NE(buffer, nullptr);
  const auto* contract = first->hal_pool->memory_contract;
  ASSERT_NE(contract, nullptr);
  EXPECT_EQ(contract->domain,
            iree_hal_device_group_memory_domain(device_->hal_device_group));
  EXPECT_EQ(device_->mem_pool_backing.cache->memory_contract, contract);
  const auto* queues =
      iree_hal_device_spec_queues(iree_hal_device_spec(device_->hal_device));
  for (iree_host_size_t i = 0; i < queues->family_count; ++i) {
    auto* family = iree_hal_device_queue_family(device_->hal_device, i);
    const auto usage = iree_hal_buffer_family_usage(buffer->hal_buffer, family);
    const auto roles = iree_hal_queue_family_spec(family)->role_flags;
    EXPECT_EQ(usage & IREE_HAL_BUFFER_USAGE_TRANSFER,
              iree_any_bit_set(roles, IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_TRANSFER)
                  ? IREE_HAL_BUFFER_USAGE_TRANSFER
                  : IREE_HAL_BUFFER_USAGE_NONE);
    EXPECT_EQ(usage & IREE_HAL_BUFFER_USAGE_DISPATCH,
              iree_any_bit_set(roles, IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_DISPATCH)
                  ? IREE_HAL_BUFFER_USAGE_DISPATCH
                  : IREE_HAL_BUFFER_USAGE_NONE);
  }
  if (device_->type == HRX_ACCELERATOR_GPU) {
    EXPECT_TRUE(
        iree_all_bits_set(iree_hal_buffer_memory_type(buffer->hal_buffer),
                          IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL));
  } else {
    const auto host = iree_hal_pool_query_host_access(first->hal_pool);
    EXPECT_EQ(host.access, IREE_HAL_MEMORY_ACCESS_ALL);
    EXPECT_EQ(host.modes,
              IREE_HAL_MAPPING_MODE_SCOPED | IREE_HAL_MAPPING_MODE_PERSISTENT);
  }
  WriteAndCheck(buffer.get(), 0x37);
  const auto* identity =
      iree_hal_buffer_memory_view(buffer->hal_buffer).backing;
  ASSERT_NE(identity, nullptr);
  const uint64_t backing_bytes = BackingStats().bytes_committed;
  EXPECT_EQ(ReservedBytes(first.get()), backing_bytes);
  EXPECT_EQ(ReservedBytes(second.get()), 0u);
  buffer.reset();
  if (device_->mem_pool_backing.pool_options.asan.quarantine_size != 0) {
    // Native ASAN keeps returned ranges poisoned until quarantine eviction.
    // Explicit trim drains that child policy while retaining the shared slab.
    iree_hal_pool_stats_t stats = {};
    iree_hal_pool_query_stats(first->hal_pool, &stats);
    EXPECT_EQ(stats.bytes_reserved, 0u);
    EXPECT_GT(stats.bytes_quarantined, 0u);
    EXPECT_EQ(ReservedBytes(first.get()), backing_bytes);
    Trim(first.get(), backing_bytes);
  }
  EXPECT_EQ(ReservedBytes(first.get()), 0u);
  EXPECT_EQ(BackingStats().bytes_committed, backing_bytes);

  buffer = Allocate(second.get());
  ASSERT_NE(buffer, nullptr);
  EXPECT_NE(first->hal_pool, second->hal_pool);
  EXPECT_EQ(second->hal_pool->memory_contract, contract);
  EXPECT_EQ(iree_hal_buffer_memory_view(buffer->hal_buffer).backing, identity);
  WriteAndCheck(buffer.get(), 0x59);
  EXPECT_EQ(ReservedBytes(first.get()), 0u);
  EXPECT_EQ(ReservedBytes(second.get()), backing_bytes);
  EXPECT_EQ(BackingStats().bytes_committed, backing_bytes);
  iree_hal_slab_cache_stats_t cache_stats = {};
  IREE_ASSERT_OK(iree_hal_slab_cache_query_stats(
      device_->mem_pool_backing.cache, &cache_stats));
  EXPECT_EQ(cache_stats.miss_count, 1u);
  EXPECT_EQ(cache_stats.hit_count, 1u);

  Trim(first.get());
  Check(buffer.get(), 0x59);
  EXPECT_EQ(BackingStats().bytes_committed, backing_bytes);
  buffer.reset();
  Trim(second.get());
  EXPECT_EQ(BackingStats().bytes_committed, 0u);
}

TEST_F(MemPoolBackingTest, SharedBackingOutlivesPoolAndItsLastBuffer) {
  auto first = CreatePool();
  ASSERT_NE(first, nullptr);
  auto buffer = Allocate(first.get());
  ASSERT_NE(buffer, nullptr);
  const auto* identity =
      iree_hal_buffer_memory_view(buffer->hal_buffer).backing;
  const uint64_t backing_bytes = BackingStats().bytes_committed;
  WriteAndCheck(buffer.get(), 0x6B);
  buffer.reset();
  first.reset();
  EXPECT_EQ(device_->mem_pool_backing.retention_head, nullptr);
  EXPECT_EQ(BackingStats().bytes_committed, backing_bytes);

  auto second = CreatePool();
  ASSERT_NE(second, nullptr);
  buffer = Allocate(second.get());
  ASSERT_NE(buffer, nullptr);
  EXPECT_EQ(iree_hal_buffer_memory_view(buffer->hal_buffer).backing, identity);
  WriteAndCheck(buffer.get(), 0x97);
  buffer.reset();
  Trim(second.get());
  EXPECT_EQ(BackingStats().bytes_committed, 0u);
}

TEST_F(MemPoolBackingTest, LogicalLimitsRemainIndependentOfSharedBacking) {
  auto first = CreatePool(1024);
  auto second = CreatePool(2048);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  hrx_buffer_t rejected = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        iree_hal_streaming_mem_pool_allocate_buffer(
                            first.get(), 1025, &rejected));
  EXPECT_EQ(rejected, nullptr);
  EXPECT_EQ(device_->mem_pool_backing.cache, nullptr);

  auto first_buffer = Allocate(first.get());
  auto second_buffer = Allocate(second.get(), 2048);
  ASSERT_NE(first_buffer, nullptr);
  ASSERT_NE(second_buffer, nullptr);
  WriteAndCheck(first_buffer.get(), 0x2A);
  WriteAndCheck(second_buffer.get(), 0xE3);
  const uint64_t backing_bytes = BackingStats().bytes_committed;
  EXPECT_EQ(ReservedBytes(first.get()) + ReservedBytes(second.get()),
            backing_bytes);
  for (auto* pool : {first.get(), second.get()}) {
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        iree_hal_streaming_mem_pool_allocate_buffer(pool, 1, &rejected));
    EXPECT_EQ(rejected, nullptr);
  }
  EXPECT_EQ(BackingStats().bytes_committed, backing_bytes);
  Buffer retained(first_buffer.get(), hrx_buffer_release);
  hrx_buffer_retain(retained.get());
  first_buffer.reset();
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      iree_hal_streaming_mem_pool_allocate_buffer(first.get(), 1, &rejected));
  EXPECT_EQ(rejected, nullptr);
  WriteAndCheck(retained.get(), 0x2B);
  retained.reset();
  first_buffer = Allocate(first.get());
  ASSERT_NE(first_buffer, nullptr);
  WriteAndCheck(first_buffer.get(), 0x58);
  Check(second_buffer.get(), 0xE3);
  EXPECT_EQ(BackingStats().bytes_committed, backing_bytes);
  first_buffer.reset();
  second_buffer.reset();
  Trim(first.get());
  Trim(second.get());
  EXPECT_EQ(BackingStats().bytes_committed, 0u);
}

TEST_F(MemPoolBackingTest, BoundedPoolChargeFollowsRetainedView) {
  // An unaligned logical size must fit exactly; native padding is not part of
  // the compatibility limit. Logical free does not return the physical charge.
  auto pool = CreatePool(1025);
  ASSERT_NE(pool, nullptr);
  auto buffer = Allocate(pool.get(), 1025);
  ASSERT_NE(buffer, nullptr);
  WriteAndCheck(buffer.get(), 0x49);
  iree_hal_streaming_mem_pool_record_logical_allocation(pool.get(), 1025);
  iree_hal_streaming_mem_pool_record_logical_free(pool.get(), 1025);
  hrx_buffer_t rejected = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      iree_hal_streaming_mem_pool_allocate_buffer(pool.get(), 1, &rejected));
  EXPECT_EQ(rejected, nullptr);

  const int64_t shape[] = {1025};
  hrx_buffer_view_t raw_view = nullptr;
  IREE_ASSERT_OK(HRX_CALL(
      hrx_buffer_view_create(buffer.get(), 1, shape, HRX_ELEMENT_TYPE_UINT_8,
                             HRX_ENCODING_TYPE_DENSE_ROW_MAJOR, &raw_view)));
  std::unique_ptr<hrx_buffer_view_s, decltype(&hrx_buffer_view_release)> view(
      raw_view, hrx_buffer_view_release);
  hrx_buffer_t borrowed_buffer = buffer.get();
  buffer.reset();
  pool.reset();
  Check(borrowed_buffer, 0x49);
  EXPECT_NE(device_->mem_pool_backing.retention_head, nullptr);
  view.reset();
  EXPECT_EQ(device_->mem_pool_backing.retention_head, nullptr);

  // Final cleanup has returned the physical backing to the shared cache.
  auto sibling = CreatePool(1025);
  buffer = Allocate(sibling.get(), 1025);
  ASSERT_NE(buffer, nullptr);
  WriteAndCheck(buffer.get(), 0x71);
  buffer.reset();
  Trim(sibling.get());
  EXPECT_EQ(BackingStats().bytes_committed, 0u);
}

TEST_F(MemPoolBackingTest, SharedRetentionFloorsSurviveSiblingTrimAndTeardown) {
  auto first = CreatePool();
  auto second = CreatePool();
  auto third = CreatePool();
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  ASSERT_NE(third, nullptr);
  auto first_buffer = Allocate(first.get());
  auto second_buffer = Allocate(second.get());
  auto third_buffer = Allocate(third.get());
  ASSERT_NE(first_buffer, nullptr);
  ASSERT_NE(second_buffer, nullptr);
  ASSERT_NE(third_buffer, nullptr);
  const uint64_t slab_bytes = ReservedBytes(first.get());
  ASSERT_GT(slab_bytes, 0u);
  EXPECT_EQ(BackingStats().bytes_committed, 3 * slab_bytes);
  SetThreshold(first.get(), slab_bytes);
  SetThreshold(second.get(), 2 * slab_bytes);
  SetThreshold(third.get(), 3 * slab_bytes);
  first_buffer.reset();
  second_buffer.reset();
  third_buffer.reset();

  Trim(first.get());
  EXPECT_EQ(BackingStats().bytes_committed, 3 * slab_bytes);
  third.reset();
  Trim(first.get());
  EXPECT_EQ(BackingStats().bytes_committed, 2 * slab_bytes);
  SetThreshold(first.get(), slab_bytes);
  SetThreshold(second.get(), slab_bytes);
  IREE_ASSERT_OK(iree_hal_streaming_mem_pool_release_unused(first.get()));
  EXPECT_EQ(BackingStats().bytes_committed, slab_bytes);

  // A larger new floor preserves available storage without creating more.
  SetThreshold(first.get(), 2 * slab_bytes);
  Trim(second.get());
  EXPECT_EQ(BackingStats().bytes_committed, slab_bytes);
  first.reset();
  Trim(second.get());
  EXPECT_EQ(BackingStats().bytes_committed, 0u);
}

TEST_F(MemPoolBackingTest, ExplicitFloorLastsUntilAutomaticRelease) {
  auto first = CreatePool();
  auto second = CreatePool();
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  auto buffer = Allocate(first.get());
  ASSERT_NE(buffer, nullptr);
  const uint64_t slab_bytes = BackingStats().bytes_committed;
  buffer.reset();
  Trim(first.get(), slab_bytes);
  Trim(second.get());
  EXPECT_EQ(BackingStats().bytes_committed, slab_bytes);
  IREE_ASSERT_OK(iree_hal_streaming_mem_pool_release_unused(first.get()));
  EXPECT_EQ(BackingStats().bytes_committed, 0u);
}

TEST_F(MemPoolBackingTest, ConcurrentPoolCreationAllocationAndTrim) {
  std::array<std::thread, 4> threads;
  for (size_t thread_index = 0; thread_index < threads.size(); ++thread_index) {
    threads[thread_index] = std::thread([&, thread_index] {
      for (size_t iteration = 0; iteration < 16; ++iteration) {
        auto pool = CreatePool(1024);
        ASSERT_NE(pool, nullptr);
        auto buffer = Allocate(pool.get());
        ASSERT_NE(buffer, nullptr);
        WriteAndCheck(buffer.get(),
                      static_cast<uint8_t>(thread_index * 16 + iteration + 1));
        IREE_ASSERT_OK(iree_hal_streaming_mem_pool_trim(pool.get(), 0));
        buffer.reset();
        IREE_ASSERT_OK(iree_hal_streaming_mem_pool_release_unused(pool.get()));
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  EXPECT_EQ(device_->mem_pool_backing.retention_head, nullptr);
  auto pool = CreatePool();
  ASSERT_NE(pool, nullptr);
  Trim(pool.get());
  EXPECT_EQ(BackingStats().bytes_committed, 0u);
}

}  // namespace
