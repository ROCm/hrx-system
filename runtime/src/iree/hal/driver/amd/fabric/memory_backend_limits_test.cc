// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/fabric/memory_backend_test_base.h"

namespace iree::hal::amd::fabric {

TEST_F(MemoryBackendTest, CapturesAllCreatorLimitsWithoutAllocatingBacking) {
  // Both devices use one allocation. The creator reports multiple bounds,
  // including a known zero, even without a live sampling source.
  native_.system_scope.limits = {
      {{{1, 2}}, 0},
      {{{1, 3}}, UINT64_C(64) << 30},
      {{{2, 3}}, UINT64_C(64) << 30},
  };
  for (uint64_t capacity : {UINT64_C(0), UINT64_C(1) << 40}) {
    SCOPED_TRACE(capacity);
    native_.system_scope.physical_capacity = capacity;
    const int scope_queries = native_.scope_query_count;
    const int profile_queries = native_.profile_query_count;
    iree_hal_pool_t* pool = nullptr;
    IREE_ASSERT_OK(CreatePool(IREE_HAL_BUFFER_USAGE_STORAGE, &pool));
    iree_hal_pool_capabilities_t capabilities;
    iree_hal_pool_query_capabilities(pool, &capabilities);
    EXPECT_EQ(capabilities.physical_capacity, capacity);
    const auto* limits = capabilities.allocation_limits;
    ASSERT_NE(limits, nullptr);
    EXPECT_TRUE(iree_hal_memory_limit_id_equal(
        limits->storage_id,
        iree_hal_pool_host_allocation_limits()->storage_id));
    ASSERT_EQ(limits->count, native_.system_scope.limits.size());
    for (iree_host_size_t i = 0; i < limits->count; ++i) {
      EXPECT_EQ(limits->values[i].limit_bytes,
                native_.system_scope.limits[i].byte_length);
      for (iree_host_size_t j = 0; j <= i; ++j) {
        EXPECT_EQ(iree_hal_memory_limit_id_equal(limits->values[i].id,
                                                 limits->values[j].id),
                  i == j);
      }
    }
    EXPECT_EQ(native_.scope_query_count, scope_queries + 1);
    EXPECT_EQ(native_.profile_query_count, profile_queries + 1);
    EXPECT_EQ(native_.create_count, 0);
    iree_hal_pool_release(pool);
  }
}

TEST_F(MemoryBackendTest, HostPlacementAndDeviceCreationShareRam) {
  native_.host_placement_enabled = true;
  native_.system_scope.limits = {{{{1, 2}}, UINT64_C(64) << 30}};
  iree_hal_pool_t* device_pool = nullptr;
  IREE_ASSERT_OK(CreatePool(IREE_HAL_BUFFER_USAGE_STORAGE, &device_pool));
  pool_options_.placement = {IREE_HAL_POOL_PLACEMENT_REQUIRED, HostNode()};
  iree_hal_pool_t* host_pool = nullptr;
  IREE_ASSERT_OK(CreatePool(IREE_HAL_BUFFER_USAGE_STORAGE, &host_pool));
  iree_hal_pool_capabilities_t device;
  iree_hal_pool_query_capabilities(device_pool, &device);
  iree_hal_pool_capabilities_t host;
  iree_hal_pool_query_capabilities(host_pool, &host);
  ASSERT_NE(device.allocation_limits, nullptr);
  ASSERT_NE(host.allocation_limits, nullptr);
  EXPECT_TRUE(
      iree_hal_memory_limit_id_equal(device.allocation_limits->storage_id,
                                     host.allocation_limits->storage_id));
  EXPECT_EQ(device.allocation_limits->count, 1u);
  EXPECT_EQ(host.allocation_limits->count, 0u);
  EXPECT_EQ(host.allocation_limits->values, nullptr);
  iree_hal_pool_release(host_pool);
  iree_hal_pool_release(device_pool);
}

TEST_F(MemoryBackendTest, DistinctEndpointsCanShareOneAllocationLimit) {
  for (auto& backend : backends_) {
    backend.native.storage_count = 2;
  }
  for (auto& scope : native_.local_scopes) {
    scope.physical_capacity = UINT64_C(16) << 30;
    scope.limits = {{{{3, 4}}, UINT64_C(24) << 30}};
  }
  iree_hal_memory_limit_id_t first_storage = {};
  iree_hal_memory_limit_id_t first_limit = {};
  for (uint32_t ordinal : {0u, 1u, 0u}) {
    SCOPED_TRACE(ordinal);
    pool_options_.placement = {IREE_HAL_POOL_PLACEMENT_REQUIRED,
                               PhysicalNode(ordinal)};
    iree_hal_pool_t* pool = nullptr;
    IREE_ASSERT_OK(CreatePool(IREE_HAL_BUFFER_USAGE_STORAGE, &pool));
    iree_hal_pool_capabilities_t capabilities;
    iree_hal_pool_query_capabilities(pool, &capabilities);
    const auto* limits = capabilities.allocation_limits;
    ASSERT_NE(limits, nullptr);
    ASSERT_EQ(limits->count, 1u);
    if (!first_storage.domain) {
      first_storage = limits->storage_id;
      first_limit = limits->values[0].id;
    }
    EXPECT_EQ(iree_hal_memory_limit_id_equal(first_storage, limits->storage_id),
              ordinal == 0);
    EXPECT_TRUE(
        iree_hal_memory_limit_id_equal(first_limit, limits->values[0].id));
    iree_hal_pool_release(pool);
  }
}

TEST_F(MemoryBackendTest, SystemBackedLocalEndpointSharesHostStorage) {
  backends_[0].native.storage_count = 2;
  native_.local_scopes[0].system_backed = true;
  pool_options_.placement = {IREE_HAL_POOL_PLACEMENT_REQUIRED, PhysicalNode(0)};
  iree_hal_pool_t* pool = nullptr;
  IREE_ASSERT_OK(CreatePool(IREE_HAL_BUFFER_USAGE_STORAGE, &pool));
  iree_hal_pool_capabilities_t capabilities;
  iree_hal_pool_query_capabilities(pool, &capabilities);
  ASSERT_NE(capabilities.allocation_limits, nullptr);
  EXPECT_TRUE(iree_hal_memory_limit_id_equal(
      capabilities.allocation_limits->storage_id,
      iree_hal_pool_host_allocation_limits()->storage_id));
  EXPECT_EQ(capabilities.allocation_limits->count, 0u);
  EXPECT_EQ(capabilities.allocation_limits->values, nullptr);
  iree_hal_pool_release(pool);
}

}  // namespace iree::hal::amd::fabric
