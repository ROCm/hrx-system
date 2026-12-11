// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/runtime/device/device.h"
#include "loom/runtime/testing/device.h"

namespace {

class DeviceGroupTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    IREE_ASSERT_OK(loom_runtime_host_create(1, nullptr, nullptr,
                                            iree_allocator_system(), &host_));
    IREE_ASSERT_OK(loom_runtime_test_driver_acquire(host_, &driver_));
  }

  static void TearDownTestSuite() {
    iree_hal_driver_release(driver_);
    loom_runtime_host_release(host_);
    driver_ = nullptr;
    host_ = nullptr;
  }

  void TearDown() override {
    for (auto* execution : executions_) {
      if (execution) {
        IREE_EXPECT_OK(loom_runtime_execution_drain(execution));
      }
      loom_runtime_execution_release(execution);
    }
    // Exchanges borrow their flag pool and shard storage, so they retire
    // before either; their waiters are already joined by each case.
    for (auto* exchange : exchanges_) {
      loom_runtime_exchange_free(exchange);
    }
    for (auto* buffer : owned_buffers_) {
      iree_hal_buffer_release(buffer);
    }
    for (auto* buffer : fixed_buffers_) {
      iree_hal_buffer_release(buffer);
    }
    for (auto* reservation : reservations_) {
      IREE_EXPECT_OK(loom_runtime_virtual_buffer_free(reservation));
    }
    IREE_EXPECT_OK(loom_runtime_device_group_free(group_));
  }

  // Distinct physical members when the linked leaf exposes at least |count|
  // devices in its own URI scheme, and otherwise its default device repeated.
  // Shard placement and exchange qualification are the subject either way;
  // only a multi-card host gives each shard a physically separate owner.
  static std::vector<std::string> MemberUris(iree_host_size_t count) {
    const auto* leaf = loom_runtime_test_device();
    const std::string scheme(leaf->driver_name.data, leaf->driver_name.size);
    iree_host_size_t available = 0;
    iree_hal_device_info_t* infos = nullptr;
    iree_status_t query = iree_hal_driver_query_available_devices(
        driver_, leaf->driver_name, iree_allocator_system(), &available,
        &infos);
    if (iree_status_is_ok(query)) {
      iree_allocator_free(iree_allocator_system(), infos);
    } else {
      available = 0;
      iree_status_ignore(query);
    }
    std::vector<std::string> uris;
    for (iree_host_size_t i = 0; i < count; ++i) {
      uris.push_back(available >= count ? scheme + "://" + std::to_string(i)
                                        : std::string(leaf->device_uri.data,
                                                      leaf->device_uri.size));
    }
    return uris;
  }

  // Sealed group over |uris|, each member keyed by its ordinal.
  void CreateGroup(const std::vector<std::string>& uris,
                   std::vector<std::string>* out_names) {
    std::vector<loom_runtime_device_options_t> options(uris.size());
    out_names->resize(uris.size());
    for (size_t i = 0; i < uris.size(); ++i) {
      (*out_names)[i] = "device" + std::to_string(i);
      options[i] = {
          .driver = driver_,
          .uri = iree_make_string_view(uris[i].data(), uris[i].size()),
          .name = iree_make_string_view((*out_names)[i].data(),
                                        (*out_names)[i].size()),
      };
    }
    IREE_ASSERT_OK(loom_runtime_device_group_allocate(
        host_, options.size(), options.data(), iree_allocator_system(),
        &group_));
  }

  // Exact physical allocation domain of one group device, or INVALID when the
  // topology exposes no unambiguous domain for it.
  uint32_t PhysicalNode(iree_host_size_t device_index) {
    const auto* topology = iree_hal_device_group_topology(
        loom_runtime_device_group_handle(group_));
    uint32_t node = IREE_HAL_TOPOLOGY_NODE_ORDINAL_INVALID;
    for (uint32_t i = 0; i < iree_hal_topology_node_count(topology); ++i) {
      const auto* candidate = iree_hal_topology_node_at(topology, i);
      if (candidate->kind == IREE_HAL_TOPOLOGY_NODE_KIND_PHYSICAL_DEVICE &&
          candidate->device_ordinal == (uint32_t)device_index) {
        if (node != IREE_HAL_TOPOLOGY_NODE_ORDINAL_INVALID) {
          return IREE_HAL_TOPOLOGY_NODE_ORDINAL_INVALID;
        }
        node = candidate->ordinal;
      }
    }
    return node;
  }

  // True while the native allocator can enforce a per-device domain. Shard
  // sets require one, so every shard-placement case skips without it.
  bool PlacementIsEnforceable(iree_host_size_t device_index, uint32_t node) {
    const iree_hal_pool_family_access_t family = {
        .family = iree_hal_queue_family(loom_runtime_device_transfer_queue(
            loom_runtime_device_group_at(group_, device_index))),
        .usage = IREE_HAL_BUFFER_USAGE_TRANSFER,
    };
    const iree_hal_slab_pool_options_t options = {
        .placement = {IREE_HAL_POOL_PLACEMENT_PREFERRED, node},
    };
    iree_hal_pool_t* qualified = nullptr;
    iree_status_t created = iree_hal_slab_pool_create(
        loom_runtime_device_group_handle(group_), {1, &family}, &options,
        iree_allocator_system(), &qualified);
    if (!iree_status_is_ok(created)) {
      iree_status_ignore(created);
      return false;
    }
    iree_hal_pool_capabilities_t capabilities;
    iree_hal_pool_query_capabilities(qualified, &capabilities);
    iree_hal_pool_release(qualified);
    return capabilities.placement.mode == IREE_HAL_POOL_PLACEMENT_REQUIRED &&
           capabilities.placement.node == node;
  }

  // Publishes a flag pool over |device_mask|, or reports that this host has no
  // native route carrying ordering storage every member can atomically reach.
  // A single-device host and a host whose peer link refuses remote atomics both
  // land here, so every exchange case skips the same way the shard-placement
  // cases do.
  bool CreateFlagPool(iree_string_view_t name, uint64_t device_mask,
                      loom_runtime_pool_t** out_pool) {
    iree_status_t created = loom_runtime_device_group_create_pool_flags(
        group_, {name, device_mask}, out_pool);
    if (iree_status_is_ok(created)) {
      return true;
    }
    // The refusal names which part of the scope has no route, so it belongs in
    // the skip reason rather than being discarded.
    char* buffer = nullptr;
    iree_host_size_t length = 0;
    iree_allocator_t allocator = iree_allocator_system();
    if (iree_status_to_string(created, &allocator, &buffer, &length)) {
      flag_pool_refusal_.assign(buffer, length);
      iree_allocator_free(iree_allocator_system(), buffer);
    }
    iree_status_ignore(created);
    return false;
  }

  // Fills |length| bytes of |buffer| at |offset| through member |member|'s own
  // timeline and joins it, so a later exchange observes settled payload.
  static iree_status_t TryFillThrough(loom_runtime_execution_t* execution,
                                      iree_hal_buffer_t* buffer,
                                      iree_device_size_t offset,
                                      uint32_t pattern,
                                      iree_device_size_t length) {
    const iree_hal_fill_region_t region = {
        .row_length = length,
        .row_count = 1,
        .slice_count = 1,
    };
    const iree_hal_transfer_operation_t fill = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_FILL,
        .fill =
            {
                .target_buffer = buffer,
                .target_offset = offset,
                .region = &region,
                .pattern = &pattern,
                .pattern_length = sizeof(pattern),
            },
    };
    uint64_t value = 0;
    IREE_RETURN_IF_ERROR(
        loom_runtime_execution_transfer(execution, 1, &fill, &value));
    return loom_runtime_execution_drain(execution);
  }

  void FillThrough(iree_host_size_t member, iree_hal_buffer_t* buffer,
                   iree_device_size_t offset, uint32_t pattern,
                   iree_device_size_t length) {
    IREE_ASSERT_OK(
        TryFillThrough(executions_[member], buffer, offset, pattern, length));
  }

  // Reads |length| bytes of |buffer| at |offset| through member |member|'s own
  // timeline. Crossing the reader to a member that did not write establishes
  // visibility rather than a local echo.
  static iree_status_t TryDownloadThrough(loom_runtime_execution_t* execution,
                                          iree_hal_buffer_t* buffer,
                                          iree_device_size_t offset,
                                          void* target,
                                          iree_device_size_t length) {
    const iree_hal_transfer_region_t region = {
        .row_length = length,
        .row_count = 1,
        .slice_count = 1,
    };
    const iree_hal_transfer_operation_t download = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
        .download =
            {
                .source_buffer = buffer,
                .source_offset = offset,
                .target = target,
                .region = &region,
            },
    };
    uint64_t value = 0;
    IREE_RETURN_IF_ERROR(
        loom_runtime_execution_transfer(execution, 1, &download, &value));
    return loom_runtime_execution_drain(execution);
  }

  void DownloadThrough(iree_host_size_t member, iree_hal_buffer_t* buffer,
                       iree_device_size_t offset, void* target,
                       iree_device_size_t length) {
    IREE_ASSERT_OK(TryDownloadThrough(executions_[member], buffer, offset,
                                      target, length));
  }

  // One-minute run queue, reported beside every measurement: an otherwise
  // identical chain measured at load 0.57 moved its median by 70%, so a figure
  // without the load it was taken under is not comparable to another.
  static double LoadAverage() {
    FILE* file = fopen("/proc/loadavg", "r");
    if (!file) {
      return -1.0;
    }
    double one_minute = -1.0;
    if (fscanf(file, "%lf", &one_minute) != 1) {
      one_minute = -1.0;
    }
    fclose(file);
    return one_minute;
  }

  // Measures the per-exchange cost of |shard_count| shards over two cards on a
  // genuine in-queue serial chain: |depth| exchanges submitted back to back
  // with nothing host mediated between them, joined once at the end. Every
  // repetition publishes a fresh pattern and is verified word for word with its
  // flags, so a wait that fired without observing its producer is caught rather
  // than timed. Declared here and defined after the fixture so the shared
  // reporting stays with the cases that read it.
  void MeasureExchangeChain(iree_host_size_t shard_count);

  // One peer-access probe over a pool declared the way a serving deployment
  // declares its bulk shard storage: loom_runtime_device_group_create_pool
  // with an explicit DEVICE placement, rather than the create_pool_shards set
  // the cases above use. |device_mask| is the pool's membership, |placement|
  // the group device whose allocation domain it requires, |reader| the group
  // device whose own queue reads the payload back, |elastic| the backing,
  // |memory_limit| the budget in bytes (zero leaves it unbudgeted) and |bytes|
  // the payload reserved, written through the placement device's queue and
  // verified through the reader's. Returns "ok" or the first refusing stage
  // and its status, so a caller reports which stage a declaration dies at
  // instead of aborting on the first one, and prints each card's own VRAM
  // accounting around the commit so the backing is attributed to a card rather
  // than assumed to be where it was asked for.
  std::string ProbePool(const char* name, uint64_t device_mask,
                        iree_host_size_t placement, iree_host_size_t reader,
                        bool elastic, uint64_t memory_limit,
                        iree_device_size_t bytes);

  // Physical granularity, independent of each device's admission budget.
  static constexpr uint64_t kSlabBytes = 2 * 1024 * 1024;
  // Shard tensor moved by one exchange, and its words.
  static constexpr iree_device_size_t kExchangeBytes = 256;
  static constexpr iree_host_size_t kExchangeWords =
      kExchangeBytes / sizeof(uint32_t);
  // Shard tensor used by the timed cases: one decode step's slice of a
  // tensor-parallel hidden state, which is the payload this primitive exists
  // to move and the payload every comparable figure was taken at.
  static constexpr iree_device_size_t kTimedExchangeBytes = 4608;
  static constexpr iree_host_size_t kTimedExchangeWords =
      kTimedExchangeBytes / sizeof(uint32_t);
  // Published and received regions of a timed shard, far enough apart that a
  // 4608-byte payload cannot alias its own source.
  static constexpr iree_device_size_t kTimedReceiveOffset =
      2 * LOOM_RUNTIME_POOL_FLAG_STRIDE;
  // Each shard's storage holds its published region and the region receiving
  // its predecessor's, one page apart so neither can alias the other.
  static constexpr iree_device_size_t kReceiveOffset =
      LOOM_RUNTIME_POOL_FLAG_STRIDE;
  // Shared workers and asynchronous I/O outliving all device resources.
  inline static loom_runtime_host_t* host_ = nullptr;
  // Exact physical driver supplied by the target-specific test leaf.
  inline static iree_hal_driver_t* driver_ = nullptr;
  // One application group, including nullable partial construction.
  loom_runtime_device_group_t* group_ = nullptr;
  // Independent model-like timelines, one per device record.
  std::array<loom_runtime_execution_t*, 2> executions_ = {};
  // Fixed storage retained through accepted transfers, including assertion
  // exits.
  std::array<iree_hal_buffer_t*, 2> fixed_buffers_ = {};
  // Independent sparse roots that prevent premature group destruction.
  std::array<loom_runtime_virtual_buffer_t*, 2> reservations_ = {};
  // Accounting borrowed through each reservation's final destruction.
  std::array<loom_runtime_storage_statistics_t, 2> statistics_ = {};
  // Download destinations outliving accepted transfers on either device.
  std::array<uint32_t, 2> output_ = {};
  // Storage reserved directly from a pool, retired before its owner.
  std::vector<iree_hal_buffer_t*> owned_buffers_;
  // Exchange plans retired before their flag pool and shard storage.
  std::vector<loom_runtime_exchange_t*> exchanges_;
  // Latest flag pool refusal, reported by the case that skipped on it.
  std::string flag_pool_refusal_;
};

TEST_F(DeviceGroupTest, LaterDeviceFailureReleasesEarlierHandle) {
  std::string invalid_uri(loom_runtime_test_device()->device_uri.data,
                          loom_runtime_test_device()->device_uri.size);
  invalid_uri.append(":?");
  for (size_t i = 0; i <= 128; ++i) {
    invalid_uri.append("x&");
  }
  const loom_runtime_device_options_t options[] = {
      {
          .driver = driver_,
          .uri = loom_runtime_test_device()->device_uri,
          .name = IREE_SV("first"),
      },
      {
          .driver = driver_,
          .uri = iree_make_string_view(invalid_uri.data(), invalid_uri.size()),
          .name = IREE_SV("second"),
      }};
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_runtime_device_group_allocate(
                            host_, IREE_ARRAYSIZE(options), options,
                            iree_allocator_system(), &group_));
  EXPECT_EQ(group_, nullptr);
}

TEST_F(DeviceGroupTest, RejectedPoolPreservesEarlierPoolAndGroup) {
  const loom_runtime_device_options_t device_options = {
      .driver = driver_,
      .uri = loom_runtime_test_device()->device_uri,
  };
  IREE_ASSERT_OK(loom_runtime_device_group_allocate(
      host_, 1, &device_options, iree_allocator_system(), &group_));
  loom_runtime_pool_options_t options = {
      .elastic = true,
      .weight_slab_size = kSlabBytes,
      .state_slab_size = kSlabBytes,
  };
  loom_runtime_pool_t* pool = nullptr;
  IREE_ASSERT_OK(loom_runtime_device_group_create_pool(
      group_, {IREE_SV("first"), 1}, &options, &pool));
  for (const uint64_t invalid_size : {UINT64_MAX, 3 * kSlabBytes}) {
    options.weight_slab_size = invalid_size;
    options.state_slab_size = invalid_size;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_runtime_device_group_create_pool(group_, {IREE_SV("invalid"), 1},
                                              &options, &pool));
    EXPECT_EQ(pool, nullptr);
    EXPECT_EQ(loom_runtime_device_group_pool_count(group_), 1u);
  }
}

TEST_F(DeviceGroupTest, IndependentSlabSizesPreserveShortTails) {
  constexpr uint64_t slab_size = 128 * 1024 * 1024;
  const loom_runtime_device_options_t options = {
      .driver = driver_,
      .uri = loom_runtime_test_device()->device_uri,
  };
  IREE_ASSERT_OK(loom_runtime_device_group_allocate(
      host_, 1, &options, iree_allocator_system(), &group_));
  const loom_runtime_pool_options_t pool_options = {
      .elastic = true,
      .weight_slab_size = slab_size,
      .state_slab_size = kSlabBytes,
  };
  loom_runtime_pool_t* storage_owner = nullptr;
  IREE_ASSERT_OK(loom_runtime_device_group_create_pool(
      group_, {IREE_SV("pool"), 1}, &pool_options, &storage_owner));
  const auto weights = loom_runtime_pool_weight_geometry(storage_owner);
  const auto state = loom_runtime_pool_state_geometry(storage_owner);
  EXPECT_EQ(weights.mapping_size, slab_size);
  EXPECT_EQ(state.mapping_size, state.minimum_size);
  EXPECT_EQ(state.backing_size, kSlabBytes);
  EXPECT_EQ(weights.granularity, state.granularity);
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate(
      loom_runtime_pool_memory(storage_owner), weights, slab_size + 1, 256,
      &statistics_[0], &reservations_[0]));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate(
      loom_runtime_pool_memory(storage_owner), state, 1, 256, &statistics_[1],
      &reservations_[1]));
  EXPECT_EQ(loom_runtime_virtual_buffer_slab_count(reservations_[0]), 2u);
  const auto demand =
      loom_runtime_virtual_buffer_missing_demand(reservations_[0]);
  const uint64_t missing_bytes =
      demand.packed_bytes + demand.weight_bytes + demand.dedicated_bytes;
  EXPECT_EQ(missing_bytes, slab_size + weights.minimum_size);
  EXPECT_EQ(statistics_[0].reserved_bytes, slab_size + weights.minimum_size);
  EXPECT_EQ(statistics_[1].reserved_bytes, state.minimum_size);
  EXPECT_EQ(statistics_[0].committed_bytes, 0u);
}

TEST_F(DeviceGroupTest, ExplicitPlacementPreservesNativeDomainThroughReuse) {
  const loom_runtime_device_options_t device_options = {
      .driver = driver_,
      .uri = loom_runtime_test_device()->device_uri,
  };
  IREE_ASSERT_OK(loom_runtime_device_group_allocate(
      host_, 1, &device_options, iree_allocator_system(), &group_));
  auto* device = loom_runtime_device_group_at(group_, 0);
  const auto* topology =
      iree_hal_device_group_topology(loom_runtime_device_group(device));
  uint32_t node = IREE_HAL_TOPOLOGY_NODE_ORDINAL_INVALID;
  for (uint32_t i = 0; i < iree_hal_topology_node_count(topology); ++i) {
    const auto* candidate = iree_hal_topology_node_at(topology, i);
    if (candidate->kind == IREE_HAL_TOPOLOGY_NODE_KIND_PHYSICAL_DEVICE &&
        candidate->device_ordinal == 0) {
      ASSERT_EQ(node, IREE_HAL_TOPOLOGY_NODE_ORDINAL_INVALID);
      node = candidate->ordinal;
    }
  }
  if (node == IREE_HAL_TOPOLOGY_NODE_ORDINAL_INVALID) {
    GTEST_SKIP() << "device has no physical allocation domain";
  }
  // Preferred placement qualifies the domain without allocating payload.
  // Automatic placement can favor shared memory even when LOCAL is available.
  const iree_hal_pool_family_access_t family = {
      .family =
          iree_hal_queue_family(loom_runtime_device_transfer_queue(device)),
      .usage = IREE_HAL_BUFFER_USAGE_TRANSFER,
  };
  const iree_hal_slab_pool_options_t qualification_options = {
      .placement = {IREE_HAL_POOL_PLACEMENT_PREFERRED, node},
  };
  iree_hal_pool_t* qualified = nullptr;
  IREE_ASSERT_OK(iree_hal_slab_pool_create(
      loom_runtime_device_group(device), {1, &family}, &qualification_options,
      iree_allocator_system(), &qualified));
  iree_hal_pool_capabilities_t capabilities;
  iree_hal_pool_query_capabilities(qualified, &capabilities);
  iree_hal_pool_release(qualified);
  if (capabilities.placement.mode != IREE_HAL_POOL_PLACEMENT_REQUIRED ||
      capabilities.placement.node != node) {
    GTEST_SKIP() << "native allocator cannot enforce physical-device placement";
  }
  loom_runtime_pool_options_t options = {
      .weight_slab_size = kSlabBytes,
      .state_slab_size = kSlabBytes,
      .placement = {LOOM_RUNTIME_POOL_PLACEMENT_DEVICE, 0},
  };
  for (uint32_t i = 0; i < 2; ++i) {
    options.elastic = i != 0;
    loom_runtime_pool_t* pool = nullptr;
    IREE_ASSERT_OK(loom_runtime_device_group_create_pool(
        group_, {i ? IREE_SV("elastic") : IREE_SV("fixed"), 1}, &options,
        &pool));
    iree_hal_pool_query_capabilities(loom_runtime_pool_storage(pool),
                                     &capabilities);
    EXPECT_EQ(capabilities.placement.mode, IREE_HAL_POOL_PLACEMENT_REQUIRED);
    EXPECT_EQ(capabilities.placement.node, node);
    IREE_ASSERT_OK(
        loom_runtime_device_create_execution(device, pool, &executions_[i]));
    if (options.elastic) {
      IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate(
          loom_runtime_pool_memory(pool),
          loom_runtime_pool_state_geometry(pool), sizeof(uint32_t), 256,
          &statistics_[i], &reservations_[i]));
    }
    for (uint32_t cycle = 0; cycle < 2; ++cycle) {
      iree_hal_buffer_t* buffer = nullptr;
      if (options.elastic) {
        IREE_ASSERT_OK(loom_runtime_virtual_buffer_commit(reservations_[i], 0,
                                                          sizeof(uint32_t)));
        buffer = loom_runtime_virtual_buffer_handle(reservations_[i]);
      } else {
        IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
            loom_runtime_pool_storage(pool),
            iree_hal_make_pool_reservation_request(4096, 0),
            iree_infinite_timeout(), &fixed_buffers_[i]));
        buffer = fixed_buffers_[i];
      }
      const uint32_t pattern = 0x12345678u + cycle;
      const iree_hal_fill_region_t operations_region_0 = {
          .row_length = sizeof(pattern),
          .row_count = 1,
          .slice_count = 1,
      };
      const iree_hal_transfer_region_t operations_region_1 = {
          .row_length = sizeof(output_[i]),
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
                      .pattern = &pattern,
                      .pattern_length = sizeof(pattern),
                  },
          },
          {
              .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
              .download =
                  {
                      .source_buffer = buffer,
                      .target = &output_[i],
                      .region = &operations_region_1,
                  },
          },
      };
      uint64_t value = 0;
      // Transfer siblings are unordered. Chain the readback after the fill
      // through the execution timeline without an intermediate host wait.
      for (const auto& operation : operations) {
        IREE_ASSERT_OK(loom_runtime_execution_transfer(executions_[i], 1,
                                                       &operation, &value));
      }
      IREE_ASSERT_OK(loom_runtime_execution_drain(executions_[i]));
      EXPECT_EQ(output_[i], pattern);
      if (options.elastic) {
        IREE_ASSERT_OK(loom_runtime_test_buffer_trim(
            loom_runtime_pool_memory(pool), reservations_[i], 0,
            IREE_HAL_WHOLE_BUFFER));
      } else {
        iree_hal_buffer_release(fixed_buffers_[i]);
        fixed_buffers_[i] = nullptr;
      }
      IREE_ASSERT_OK(loom_runtime_test_pool_trim_and_drain(pool, 0));
    }
  }
}

TEST_F(DeviceGroupTest, SeparateBudgetsAndWholeGroupLifetime) {
  const loom_runtime_device_options_t options[] = {
      {
          .driver = driver_,
          .uri = loom_runtime_test_device()->device_uri,
          .name = IREE_SV("first"),
      },
      {
          .driver = driver_,
          .uri = loom_runtime_test_device()->device_uri,
          .name = IREE_SV("second"),
      }};
  IREE_ASSERT_OK(loom_runtime_device_group_allocate(
      host_, IREE_ARRAYSIZE(options), options, iree_allocator_system(),
      &group_));
  auto* first = loom_runtime_device_group_at(group_, 0);
  auto* second = loom_runtime_device_group_at(group_, 1);
  loom_runtime_pool_t* pools[2] = {};
  for (iree_host_size_t i = 0; i < 2; ++i) {
    const loom_runtime_pool_options_t pool_options = {
        .elastic = true,
        .weight_slab_size = kSlabBytes,
        .state_slab_size = kSlabBytes,
        .memory_limit = (i + 1) * kSlabBytes,
    };
    IREE_ASSERT_OK(loom_runtime_device_group_create_pool(
        group_, {options[i].name, UINT64_C(1) << i}, &pool_options, &pools[i]));
  }
  EXPECT_EQ(loom_runtime_device_group(first),
            loom_runtime_device_group(second));
  EXPECT_NE(loom_runtime_pool_memory(pools[0]),
            loom_runtime_pool_memory(pools[1]));
  EXPECT_NE(loom_runtime_pool_residency_cache(pools[0]),
            loom_runtime_pool_residency_cache(pools[1]));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate(
      loom_runtime_pool_memory(pools[1]),
      loom_runtime_pool_state_geometry(pools[1]), 2 * kSlabBytes, 256,
      &statistics_[1], &reservations_[1]));
  // Only the last record has a reservation. Rejection must preserve the first
  // record's resources too; it can still admit work after the failed teardown.
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION,
                        loom_runtime_device_group_free(group_));
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_allocate(
      loom_runtime_pool_memory(pools[0]),
      loom_runtime_pool_state_geometry(pools[0]), 2 * kSlabBytes, 256,
      &statistics_[0], &reservations_[0]));
  // Fill the first physical state parent before testing the independent pool's
  // limit. Smaller mappings within that parent consume no additional native
  // capacity.
  IREE_ASSERT_OK(
      loom_runtime_virtual_buffer_commit(reservations_[0], 0, kSlabBytes));
  IREE_ASSERT_OK(
      loom_runtime_virtual_buffer_commit(reservations_[1], 0, 2 * kSlabBytes));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_RESOURCE_EXHAUSTED,
      loom_runtime_virtual_buffer_commit(reservations_[0], kSlabBytes, 4));
  for (iree_host_size_t i = 0; i < 2; ++i) {
    auto* device = loom_runtime_device_group_at(group_, i);
    IREE_ASSERT_OK(loom_runtime_device_create_execution(device, pools[i],
                                                        &executions_[i]));
    auto* buffer = loom_runtime_virtual_buffer_handle(reservations_[i]);
    const uint32_t pattern = 0x12345678u + i;
    const iree_hal_fill_region_t fill_region = {
        .row_length = sizeof(pattern),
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
    const iree_hal_transfer_region_t download_region = {
        .row_length = sizeof(output_[i]),
        .row_count = 1,
        .slice_count = 1,
    };
    const iree_hal_transfer_operation_t download = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
        .download =
            {
                .source_buffer = buffer,
                .target = &output_[i],
                .region = &download_region,
            },
    };
    uint64_t value = 0;
    IREE_ASSERT_OK(
        loom_runtime_execution_transfer(executions_[i], 1, &fill, &value));
    IREE_ASSERT_OK(
        loom_runtime_execution_transfer(executions_[i], 1, &download, &value));
    IREE_ASSERT_OK(loom_runtime_execution_drain(executions_[i]));
    EXPECT_EQ(output_[i], pattern);
  }

  IREE_ASSERT_OK(loom_runtime_test_buffer_trim(
      loom_runtime_pool_memory(pools[1]), reservations_[1], 0,
      IREE_HAL_WHOLE_BUFFER));
  EXPECT_EQ(loom_runtime_pool_statistics(pools[0]).retained.committed_bytes,
            kSlabBytes);
  IREE_ASSERT_OK(
      loom_runtime_memory_pool_await(loom_runtime_pool_memory(pools[1])));
  const auto detached = loom_runtime_pool_statistics(pools[1]).retained;
  EXPECT_EQ(detached.committed_bytes, 2 * kSlabBytes);
  EXPECT_EQ(detached.cached_bytes, 2 * kSlabBytes);
}

TEST_F(DeviceGroupTest, ShardSetRejectsDeclarationsThatCannotBeHonored) {
  const loom_runtime_device_options_t options = {
      .driver = driver_,
      .uri = loom_runtime_test_device()->device_uri,
  };
  IREE_ASSERT_OK(loom_runtime_device_group_allocate(
      host_, 1, &options, iree_allocator_system(), &group_));
  std::array<loom_runtime_pool_t*, 4> pools = {};
  const loom_runtime_pool_shard_options_t accepted = {
      .name_prefix = IREE_SV("shards"),
      .device_mask = 1,
      .shard_count = 2,
  };
  // A shard count outside the storage-set bound never reaches membership.
  for (const iree_host_size_t shard_count :
       {iree_host_size_t{0},
        iree_host_size_t{LOOM_RUNTIME_POOL_MAX_SHARD_COUNT + 1}}) {
    loom_runtime_pool_shard_options_t rejected = accepted;
    rejected.shard_count = shard_count;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          loom_runtime_device_group_create_pool_shards(
                              group_, &rejected, pools.data()));
  }
  // An absent key prefix, an explicit placement that would override each
  // shard's owner, and membership outside the group are each rejected before
  // any storage exists.
  loom_runtime_pool_shard_options_t invalid[4] = {accepted, accepted, accepted,
                                                  accepted};
  invalid[0].name_prefix = iree_string_view_empty();
  invalid[1].options.placement = {LOOM_RUNTIME_POOL_PLACEMENT_DEVICE, 0};
  invalid[2].device_mask = 0;
  invalid[3].device_mask = 2;
  for (const auto& rejected : invalid) {
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          loom_runtime_device_group_create_pool_shards(
                              group_, &rejected, pools.data()));
    EXPECT_EQ(pools[0], nullptr);
    EXPECT_EQ(pools[1], nullptr);
  }
  EXPECT_EQ(loom_runtime_device_group_pool_count(group_), 0u);
  // A pool this group does not own is outside every exchange.
  EXPECT_EQ(loom_runtime_device_group_pool_exchange_mask(group_, nullptr), 0u);
}

TEST_F(DeviceGroupTest, ShardSetPlacesEveryShardWithinOneExchangeScope) {
  constexpr iree_host_size_t kMemberCount = 2;
  std::vector<std::string> names;
  CreateGroup(MemberUris(kMemberCount), &names);
  std::array<uint32_t, kMemberCount> nodes = {};
  for (iree_host_size_t i = 0; i < kMemberCount; ++i) {
    nodes[i] = PhysicalNode(i);
    if (nodes[i] == IREE_HAL_TOPOLOGY_NODE_ORDINAL_INVALID ||
        !PlacementIsEnforceable(i, nodes[i])) {
      GTEST_SKIP() << "group device " << i
                   << " cannot own a shard's allocation domain";
    }
  }
  // A shard count larger than the membership proves the count is a model
  // property: owners repeat in ascending group order while every shard keeps
  // the same whole-set exchange scope.
  const loom_runtime_pool_shard_options_t shard_options = {
      .name_prefix = IREE_SV("shards"),
      .device_mask = (UINT64_C(1) << kMemberCount) - 1,
      .shard_count = 2 * kMemberCount,
  };
  std::array<loom_runtime_pool_t*, 2 * kMemberCount> shards = {};
  IREE_ASSERT_OK(loom_runtime_device_group_create_pool_shards(
      group_, &shard_options, shards.data()));
  ASSERT_EQ(loom_runtime_device_group_pool_count(group_),
            shard_options.shard_count);
  const auto* bindings = loom_runtime_device_group_pool_bindings(group_);
  for (iree_host_size_t shard = 0; shard < shard_options.shard_count; ++shard) {
    ASSERT_NE(shards[shard], nullptr);
    EXPECT_EQ(shards[shard], loom_runtime_device_group_pool_at(group_, shard));
    EXPECT_EQ(std::string(bindings[shard].name.data, bindings[shard].name.size),
              "shards." + std::to_string(shard));
    EXPECT_EQ(
        loom_runtime_device_group_pool_exchange_mask(group_, shards[shard]),
        shard_options.device_mask);
    iree_hal_pool_capabilities_t capabilities;
    iree_hal_pool_query_capabilities(loom_runtime_pool_storage(shards[shard]),
                                     &capabilities);
    EXPECT_EQ(capabilities.placement.mode, IREE_HAL_POOL_PLACEMENT_REQUIRED);
    EXPECT_EQ(capabilities.placement.node, nodes[shard % kMemberCount]);
  }
}

// Every shard is reachable by every member on both routes a shard set is used
// through, and both are qualified when the set is created rather than at the
// first copy or the first dispatch. A peer load is the STORAGE half: the
// reading device's dispatch family has to be admitted to the owner's storage,
// because binding-table validation resolves a buffer's contract for the family
// that executes and never asks which device allocated it.
TEST_F(DeviceGroupTest, ShardSetQualifiesPeerDispatchAndTransferAccess) {
  constexpr iree_host_size_t kMemberCount = 2;
  std::vector<std::string> names;
  CreateGroup(MemberUris(kMemberCount), &names);
  for (iree_host_size_t i = 0; i < kMemberCount; ++i) {
    const uint32_t node = PhysicalNode(i);
    if (node == IREE_HAL_TOPOLOGY_NODE_ORDINAL_INVALID ||
        !PlacementIsEnforceable(i, node)) {
      GTEST_SKIP() << "group device " << i
                   << " cannot own a shard's allocation domain";
    }
  }
  const loom_runtime_pool_shard_options_t shard_options = {
      .name_prefix = IREE_SV("hidden"),
      .device_mask = (UINT64_C(1) << kMemberCount) - 1,
      .shard_count = kMemberCount,
  };
  std::array<loom_runtime_pool_t*, kMemberCount> shards = {};
  IREE_ASSERT_OK(loom_runtime_device_group_create_pool_shards(
      group_, &shard_options, shards.data()));
  for (iree_host_size_t shard = 0; shard < kMemberCount; ++shard) {
    const iree_hal_pool_t* storage = loom_runtime_pool_storage(shards[shard]);
    for (iree_host_size_t member = 0; member < kMemberCount; ++member) {
      auto* device = loom_runtime_device_group_at(group_, member);
      IREE_EXPECT_OK(iree_hal_pool_validate_family_usage(
          storage,
          iree_hal_queue_family(loom_runtime_device_transfer_queue(device)),
          IREE_HAL_BUFFER_USAGE_TRANSFER));
      IREE_EXPECT_OK(iree_hal_pool_validate_family_usage(
          storage,
          iree_hal_queue_family(loom_runtime_device_dispatch_queue(device)),
          IREE_HAL_BUFFER_USAGE_STORAGE));
    }
  }
}

TEST_F(DeviceGroupTest, ShardTensorsTransferBetweenOwnerDevices) {
  constexpr iree_host_size_t kMemberCount = 2;
  std::vector<std::string> names;
  CreateGroup(MemberUris(kMemberCount), &names);
  for (iree_host_size_t i = 0; i < kMemberCount; ++i) {
    const uint32_t node = PhysicalNode(i);
    if (node == IREE_HAL_TOPOLOGY_NODE_ORDINAL_INVALID ||
        !PlacementIsEnforceable(i, node)) {
      GTEST_SKIP() << "group device " << i
                   << " cannot own a shard's allocation domain";
    }
  }
  const loom_runtime_pool_shard_options_t shard_options = {
      .name_prefix = IREE_SV("weights"),
      .device_mask = (UINT64_C(1) << kMemberCount) - 1,
      .shard_count = kMemberCount,
  };
  std::array<loom_runtime_pool_t*, kMemberCount> shards = {};
  IREE_ASSERT_OK(loom_runtime_device_group_create_pool_shards(
      group_, &shard_options, shards.data()));
  for (iree_host_size_t i = 0; i < kMemberCount; ++i) {
    IREE_ASSERT_OK(loom_runtime_device_create_execution(
        loom_runtime_device_group_at(group_, i), shards[i], &executions_[i]));
    IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
        loom_runtime_pool_storage(shards[i]),
        iree_hal_make_pool_reservation_request(4096, 0),
        iree_infinite_timeout(), &fixed_buffers_[i]));
  }
  const iree_hal_fill_region_t fill_region = {
      .row_length = sizeof(uint32_t),
      .row_count = 1,
      .slice_count = 1,
  };
  const iree_hal_transfer_region_t word_region = {
      .row_length = sizeof(uint32_t),
      .row_count = 1,
      .slice_count = 1,
  };
  // Each direction writes its source shard on that shard's owner, then reads
  // it back through the other member's queue with one device-to-device copy.
  // The executing queue's family is in both shards' memory scope, so nothing
  // on this path stages through the host.
  for (iree_host_size_t source = 0; source < kMemberCount; ++source) {
    const iree_host_size_t target = (source + 1) % kMemberCount;
    const uint32_t pattern = 0x5a5a0000u + (uint32_t)source;
    const iree_hal_transfer_operation_t fill = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_FILL,
        .fill =
            {
                .target_buffer = fixed_buffers_[source],
                .region = &fill_region,
                .pattern = &pattern,
                .pattern_length = sizeof(pattern),
            },
    };
    uint64_t value = 0;
    IREE_ASSERT_OK(
        loom_runtime_execution_transfer(executions_[source], 1, &fill, &value));
    IREE_ASSERT_OK(loom_runtime_execution_drain(executions_[source]));
    const iree_hal_transfer_operation_t copy = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_COPY,
        .copy =
            {
                .source_buffer = fixed_buffers_[source],
                .target_buffer = fixed_buffers_[target],
                .region = &word_region,
            },
    };
    const iree_hal_transfer_operation_t download = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
        .download =
            {
                .source_buffer = fixed_buffers_[target],
                .target = &output_[target],
                .region = &word_region,
            },
    };
    output_[target] = 0;
    IREE_ASSERT_OK(
        loom_runtime_execution_transfer(executions_[target], 1, &copy, &value));
    IREE_ASSERT_OK(loom_runtime_execution_transfer(executions_[target], 1,
                                                   &download, &value));
    IREE_ASSERT_OK(loom_runtime_execution_drain(executions_[target]));
    EXPECT_EQ(output_[target], pattern);
  }
}

TEST_F(DeviceGroupTest, FlagPoolAndExchangeRejectDeclarationsBeforeStorage) {
  const loom_runtime_device_options_t options = {
      .driver = driver_,
      .uri = loom_runtime_test_device()->device_uri,
  };
  IREE_ASSERT_OK(loom_runtime_device_group_allocate(
      host_, 1, &options, iree_allocator_system(), &group_));
  // A flag pool shares every key and membership rule with an ordinary pool.
  loom_runtime_pool_t* pool = nullptr;
  for (const loom_runtime_pool_binding_t rejected :
       {loom_runtime_pool_binding_t{iree_string_view_empty(), 1},
        loom_runtime_pool_binding_t{IREE_SV("flags"), 0},
        loom_runtime_pool_binding_t{IREE_SV("flags"), 2},
        loom_runtime_pool_binding_t{IREE_SV("flag pool"), 1}}) {
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_runtime_device_group_create_pool_flags(group_, rejected, &pool));
    EXPECT_EQ(pool, nullptr);
  }
  EXPECT_EQ(loom_runtime_device_group_pool_count(group_), 0u);
  // An exchange's shape is rejected before it needs storage of any kind, and a
  // pool this group does not own can never carry its ordering.
  const loom_runtime_exchange_shard_t shard = {};
  loom_runtime_exchange_t* exchange = nullptr;
  for (const iree_host_size_t shard_count :
       {iree_host_size_t{0},
        iree_host_size_t{LOOM_RUNTIME_POOL_MAX_FLAG_SLOT_COUNT + 1}}) {
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_runtime_exchange_create(group_, nullptr, shard_count, &shard,
                                     kExchangeBytes, &exchange));
  }
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_runtime_exchange_create(group_, nullptr, 1, &shard, 0, &exchange));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_runtime_exchange_create(group_, nullptr, 1, &shard, kExchangeBytes,
                                   &exchange));
  EXPECT_EQ(exchange, nullptr);
}

TEST_F(DeviceGroupTest, FlagPoolCarriesPeerAtomicsOutsideShardDomains) {
  constexpr iree_host_size_t kMemberCount = 2;
  constexpr uint64_t kMemberMask = (UINT64_C(1) << kMemberCount) - 1;
  std::vector<std::string> names;
  CreateGroup(MemberUris(kMemberCount), &names);
  loom_runtime_pool_t* flags = nullptr;
  if (!CreateFlagPool(IREE_SV("flags"), kMemberMask, &flags)) {
    GTEST_SKIP() << "no native route carries peer-visible ordering flags: "
                 << flag_pool_refusal_;
  }
  EXPECT_EQ(loom_runtime_device_group_pool_exchange_mask(group_, flags),
            kMemberMask);
  // Storage required onto one member's physical domain is exactly what a peer
  // cannot atomically reach, so a flag pool never reports such a placement.
  iree_hal_pool_capabilities_t capabilities;
  iree_hal_pool_query_capabilities(loom_runtime_pool_storage(flags),
                                   &capabilities);
  EXPECT_NE(capabilities.placement.mode, IREE_HAL_POOL_PLACEMENT_REQUIRED);
  // Every member's queue site advertises the exact 32-bit wait and store the
  // handshake is built from, in both coherence domains.
  constexpr iree_hal_atomic_operation_flags_t kWaitStore =
      IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT |
      IREE_HAL_ATOMIC_OPERATION_FLAG_STORE;
  for (iree_host_size_t i = 0; i < kMemberCount; ++i) {
    // The site queried is the exchange lane the pool's scope actually names;
    // another family of the same device is simply unqualified storage.
    iree_hal_queue_t* lane = loom_runtime_device_exchange_queue(
        loom_runtime_device_group_at(group_, i));
    ASSERT_NE(lane, nullptr) << "member " << i;
    const iree_hal_memory_site_t site = {IREE_HAL_MEMORY_SITE_QUEUE,
                                         iree_hal_queue_family(lane)};
    iree_hal_memory_scope_t scope = {};
    IREE_ASSERT_OK(iree_hal_device_group_resolve_memory_scope(
        loom_runtime_device_group_handle(group_), site, &scope));
    const auto operations = iree_hal_pool_query_atomic_operations(
        loom_runtime_pool_storage(flags), scope);
    EXPECT_EQ(operations.device_scope_32 & kWaitStore, kWaitStore)
        << "member " << i;
    EXPECT_EQ(operations.system_scope_32 & kWaitStore, kWaitStore)
        << "member " << i;
    // Zero-compute atomics are deliberately absent from the requested scope:
    // this memory advertises none even where its family does, and requiring
    // them has no native route at all. The wait is therefore a shader spin.
    const auto zero_compute =
        iree_hal_pool_query_zero_compute_atomic_operations(
            loom_runtime_pool_storage(flags), scope);
    EXPECT_EQ(zero_compute.device_scope_32 & kWaitStore, 0u) << "member " << i;
  }
  // One slot per page.
  iree_hal_buffer_t* set = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      loom_runtime_pool_storage(flags),
      loom_runtime_pool_flag_reservation(kMemberCount), iree_infinite_timeout(),
      &set));
  owned_buffers_.push_back(set);
  EXPECT_GE(iree_hal_buffer_byte_length(set),
            kMemberCount * LOOM_RUNTIME_POOL_FLAG_STRIDE);
  EXPECT_EQ(loom_runtime_pool_flag_offset(1), LOOM_RUNTIME_POOL_FLAG_STRIDE);
}

// Reports, per member, which atomic operations the ordering flag pool actually
// guarantees at each access site: the queue site of the exchange lane, the
// queue site of the lane models dispatch on, and the PROGRAM site of that same
// dispatch family. A kernel that spins on a flag word issues its atomic at the
// PROGRAM site, so that column is what such a spin may rely on; an unqualified
// site reports zero.
TEST_F(DeviceGroupTest, FlagPoolAtomicSitesReportWhatAKernelMayRelyOn) {
  constexpr iree_host_size_t kMemberCount = 2;
  constexpr uint64_t kMemberMask = (UINT64_C(1) << kMemberCount) - 1;
  std::vector<std::string> names;
  CreateGroup(MemberUris(kMemberCount), &names);
  loom_runtime_pool_t* flags = nullptr;
  if (!CreateFlagPool(IREE_SV("flags"), kMemberMask, &flags)) {
    GTEST_SKIP() << "no native route carries peer-visible ordering flags: "
                 << flag_pool_refusal_;
  }
  const iree_hal_pool_t* storage = loom_runtime_pool_storage(flags);
  for (iree_host_size_t i = 0; i < kMemberCount; ++i) {
    auto* device = loom_runtime_device_group_at(group_, i);
    const iree_hal_queue_family_t* exchange =
        iree_hal_queue_family(loom_runtime_device_exchange_queue(device));
    const iree_hal_queue_family_t* dispatch =
        iree_hal_queue_family(loom_runtime_device_dispatch_queue(device));
    fprintf(stderr, "member %d exchange_family=%p dispatch_family=%p same=%d\n",
            (int)i, (const void*)exchange, (const void*)dispatch,
            exchange == dispatch ? 1 : 0);
    struct {
      const char* label;
      iree_hal_memory_site_t site;
    } probes[] = {
        {"QUEUE(exchange)", {IREE_HAL_MEMORY_SITE_QUEUE, exchange}},
        {"QUEUE(dispatch)", {IREE_HAL_MEMORY_SITE_QUEUE, dispatch}},
        {"PROGRAM(exchange)", {IREE_HAL_MEMORY_SITE_PROGRAM, exchange}},
        {"PROGRAM(dispatch)", {IREE_HAL_MEMORY_SITE_PROGRAM, dispatch}},
    };
    for (const auto& probe : probes) {
      iree_hal_memory_scope_t scope = {};
      iree_status_t resolved = iree_hal_device_group_resolve_memory_scope(
          loom_runtime_device_group_handle(group_), probe.site, &scope);
      if (!iree_status_is_ok(resolved)) {
        fprintf(stderr, "  member %d %-18s RESOLVE FAILED\n", (int)i,
                probe.label);
        iree_status_ignore(resolved);
        continue;
      }
      const auto ops = iree_hal_pool_query_atomic_operations(storage, scope);
      fprintf(stderr,
              "  member %d %-18s device32=0x%08x system32=0x%08x\n", (int)i,
              probe.label, ops.device_scope_32, ops.system_scope_32);
    }
  }
}

// Moves every shard tensor to the next shard's owner with no cross-device
// semaphore edge, and verifies the exchanged VALUES rather than liveness: each
// repetition publishes a fresh pattern, so a wait that fired without observing
// its producer leaves the previous repetition's pattern in the received region.
// The flag word is read back and compared every repetition too.
TEST_F(DeviceGroupTest, ShardTensorsExchangeThroughPeerWrittenFlags) {
  constexpr iree_host_size_t kMemberCount = 2;
  constexpr iree_host_size_t kShardCount = 2;
  constexpr int kReps = 16;
  std::vector<std::string> names;
  CreateGroup(MemberUris(kMemberCount), &names);
  for (iree_host_size_t i = 0; i < kMemberCount; ++i) {
    const uint32_t node = PhysicalNode(i);
    if (node == IREE_HAL_TOPOLOGY_NODE_ORDINAL_INVALID ||
        !PlacementIsEnforceable(i, node)) {
      GTEST_SKIP() << "group device " << i
                   << " cannot own a shard's allocation domain";
    }
  }
  const loom_runtime_pool_shard_options_t shard_options = {
      .name_prefix = IREE_SV("weights"),
      .device_mask = (UINT64_C(1) << kMemberCount) - 1,
      .shard_count = kShardCount,
  };
  std::array<loom_runtime_pool_t*, kShardCount> shards = {};
  IREE_ASSERT_OK(loom_runtime_device_group_create_pool_shards(
      group_, &shard_options, shards.data()));
  loom_runtime_pool_t* flags = nullptr;
  if (!CreateFlagPool(IREE_SV("flags"), shard_options.device_mask, &flags)) {
    GTEST_SKIP() << "no native route carries peer-visible ordering flags: "
                 << flag_pool_refusal_;
  }
  for (iree_host_size_t i = 0; i < kMemberCount; ++i) {
    IREE_ASSERT_OK(loom_runtime_device_create_execution(
        loom_runtime_device_group_at(group_, i), shards[i], &executions_[i]));
  }
  // Each shard publishes from its own storage and receives one page later, so
  // a ring step never reads the region it is concurrently written into.
  std::array<loom_runtime_exchange_shard_t, kShardCount> plan = {};
  for (iree_host_size_t i = 0; i < kShardCount; ++i) {
    iree_hal_buffer_t* buffer = nullptr;
    IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
        loom_runtime_pool_storage(shards[i]),
        iree_hal_make_pool_reservation_request(
            kReceiveOffset + LOOM_RUNTIME_POOL_FLAG_STRIDE, 256),
        iree_infinite_timeout(), &buffer));
    owned_buffers_.push_back(buffer);
    plan[i] = {
        .device_index = (uint32_t)(i % kMemberCount),
        .source = buffer,
        .source_offset = 0,
        .target = buffer,
        .target_offset = kReceiveOffset,
    };
    FillThrough(i % kMemberCount, buffer, kReceiveOffset, 0xDEADBEEFu,
                kExchangeBytes);
  }
  loom_runtime_exchange_t* exchange = nullptr;
  IREE_ASSERT_OK(loom_runtime_exchange_create(
      group_, flags, kShardCount, plan.data(), kExchangeBytes, &exchange));
  exchanges_.push_back(exchange);
  // Creation primes the set for sense 0, so no slot can be satisfied by
  // storage that merely happened to be reserved with the awaited value in it.
  for (iree_host_size_t i = 0; i < kShardCount; ++i) {
    uint32_t initial = 0xFFFFFFFFu;
    DownloadThrough(0, loom_runtime_exchange_flags(exchange),
                    loom_runtime_pool_flag_offset(i), &initial,
                    sizeof(initial));
    EXPECT_EQ(initial, i + 1 == kShardCount ? 0u : 1u) << "flag slot " << i;
  }
  for (int rep = 0; rep < kReps; ++rep) {
    for (iree_host_size_t i = 0; i < kShardCount; ++i) {
      FillThrough(i % kMemberCount, plan[i].source, plan[i].source_offset,
                  0x10000000u + (uint32_t)rep * 0x100u + (uint32_t)i,
                  kExchangeBytes);
    }
    uint32_t sense = 0xFFFFFFFFu;
    IREE_ASSERT_OK(loom_runtime_exchange_submit(exchange, &sense));
    EXPECT_EQ(sense, (uint32_t)rep & 1u);
    IREE_ASSERT_OK(
        loom_runtime_exchange_await(exchange, iree_make_timeout_ms(5000)));
    for (iree_host_size_t i = 0; i < kShardCount; ++i) {
      const iree_host_size_t next = (i + 1) % kShardCount;
      const uint32_t expected =
          0x10000000u + (uint32_t)rep * 0x100u + (uint32_t)i;
      std::vector<uint32_t> received(kExchangeWords, 0u);
      // Read the received region through the member that did NOT publish it
      // whenever the ring crosses devices.
      DownloadThrough(next % kMemberCount, plan[next].target,
                      plan[next].target_offset, received.data(),
                      kExchangeBytes);
      for (iree_host_size_t word = 0; word < received.size(); ++word) {
        ASSERT_EQ(received[word], expected)
            << "rep " << rep << " shard " << i << " word " << word;
      }
      uint32_t flag = 0xFFFFFFFFu;
      DownloadThrough(0, loom_runtime_exchange_flags(exchange),
                      loom_runtime_pool_flag_offset(i), &flag, sizeof(flag));
      ASSERT_EQ(flag, loom_runtime_exchange_flag_value(exchange, i, sense))
          << "rep " << rep << " flag slot " << i;
    }
  }
}

// A shard count larger than the membership packs several shards per card. Each
// card still hosts exactly one atomic waiter, whose observations are chained on
// that card's own semaphore; two concurrent shader spins on one device collapse
// exchange throughput, so the plan never creates a second waiter.
TEST_F(DeviceGroupTest, PackedShardsExchangeWithOneWaiterPerDevice) {
  constexpr iree_host_size_t kMemberCount = 2;
  constexpr iree_host_size_t kShardCount = 4;
  std::vector<std::string> names;
  CreateGroup(MemberUris(kMemberCount), &names);
  for (iree_host_size_t i = 0; i < kMemberCount; ++i) {
    const uint32_t node = PhysicalNode(i);
    if (node == IREE_HAL_TOPOLOGY_NODE_ORDINAL_INVALID ||
        !PlacementIsEnforceable(i, node)) {
      GTEST_SKIP() << "group device " << i
                   << " cannot own a shard's allocation domain";
    }
  }
  const loom_runtime_pool_shard_options_t shard_options = {
      .name_prefix = IREE_SV("weights"),
      .device_mask = (UINT64_C(1) << kMemberCount) - 1,
      .shard_count = kShardCount,
  };
  std::array<loom_runtime_pool_t*, kShardCount> shards = {};
  IREE_ASSERT_OK(loom_runtime_device_group_create_pool_shards(
      group_, &shard_options, shards.data()));
  loom_runtime_pool_t* flags = nullptr;
  if (!CreateFlagPool(IREE_SV("flags"), shard_options.device_mask, &flags)) {
    GTEST_SKIP() << "no native route carries peer-visible ordering flags: "
                 << flag_pool_refusal_;
  }
  for (iree_host_size_t i = 0; i < kMemberCount; ++i) {
    IREE_ASSERT_OK(loom_runtime_device_create_execution(
        loom_runtime_device_group_at(group_, i), shards[i], &executions_[i]));
  }
  std::array<loom_runtime_exchange_shard_t, kShardCount> plan = {};
  for (iree_host_size_t i = 0; i < kShardCount; ++i) {
    iree_hal_buffer_t* buffer = nullptr;
    IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
        loom_runtime_pool_storage(shards[i]),
        iree_hal_make_pool_reservation_request(
            kReceiveOffset + LOOM_RUNTIME_POOL_FLAG_STRIDE, 256),
        iree_infinite_timeout(), &buffer));
    owned_buffers_.push_back(buffer);
    plan[i] = {
        .device_index = (uint32_t)(i % kMemberCount),
        .source = buffer,
        .source_offset = 0,
        .target = buffer,
        .target_offset = kReceiveOffset,
    };
    FillThrough(i % kMemberCount, buffer, 0, 0x5a5a0000u + (uint32_t)i,
                kExchangeBytes);
    FillThrough(i % kMemberCount, buffer, kReceiveOffset, 0xDEADBEEFu,
                kExchangeBytes);
  }
  loom_runtime_exchange_t* exchange = nullptr;
  IREE_ASSERT_OK(loom_runtime_exchange_create(
      group_, flags, kShardCount, plan.data(), kExchangeBytes, &exchange));
  exchanges_.push_back(exchange);
  uint32_t sense = 0xFFFFFFFFu;
  IREE_ASSERT_OK(loom_runtime_exchange_submit(exchange, &sense));
  EXPECT_EQ(sense, 0u);
  IREE_ASSERT_OK(
      loom_runtime_exchange_await(exchange, iree_make_timeout_ms(5000)));
  for (iree_host_size_t i = 0; i < kShardCount; ++i) {
    const iree_host_size_t next = (i + 1) % kShardCount;
    std::vector<uint32_t> received(kExchangeWords, 0u);
    DownloadThrough(next % kMemberCount, plan[next].target,
                    plan[next].target_offset, received.data(), kExchangeBytes);
    for (iree_host_size_t word = 0; word < received.size(); ++word) {
      ASSERT_EQ(received[word], 0x5a5a0000u + (uint32_t)i)
          << "shard " << i << " word " << word;
    }
    uint32_t flag = 0xFFFFFFFFu;
    DownloadThrough(0, loom_runtime_exchange_flags(exchange),
                    loom_runtime_pool_flag_offset(i), &flag, sizeof(flag));
    ASSERT_EQ(flag, loom_runtime_exchange_flag_value(exchange, i, sense))
        << "flag slot " << i;
  }
}

void DeviceGroupTest::MeasureExchangeChain(iree_host_size_t shard_count) {
  constexpr iree_host_size_t kMemberCount = 2;
  // Chain lengths: one exchange, where the host's own submit and join dominate,
  // and the two serving depths a decode step issues back to back.
  const std::array<int, 3> kDepths = {1, 24, 48};
  constexpr int kIterations = 120;
  constexpr int kWarmup = 20;

  std::vector<std::string> names;
  CreateGroup(MemberUris(kMemberCount), &names);
  for (iree_host_size_t i = 0; i < kMemberCount; ++i) {
    const uint32_t node = PhysicalNode(i);
    if (node == IREE_HAL_TOPOLOGY_NODE_ORDINAL_INVALID ||
        !PlacementIsEnforceable(i, node)) {
      GTEST_SKIP() << "group device " << i
                   << " cannot own a shard's allocation domain";
    }
  }
  const loom_runtime_pool_shard_options_t shard_options = {
      .name_prefix = IREE_SV("weights"),
      .device_mask = (UINT64_C(1) << kMemberCount) - 1,
      .shard_count = shard_count,
  };
  std::vector<loom_runtime_pool_t*> shards(shard_count, nullptr);
  IREE_ASSERT_OK(loom_runtime_device_group_create_pool_shards(
      group_, &shard_options, shards.data()));
  loom_runtime_pool_t* flags = nullptr;
  if (!CreateFlagPool(IREE_SV("flags"), shard_options.device_mask, &flags)) {
    GTEST_SKIP() << "no native route carries peer-visible ordering flags: "
                 << flag_pool_refusal_;
  }
  for (iree_host_size_t i = 0; i < kMemberCount; ++i) {
    IREE_ASSERT_OK(loom_runtime_device_create_execution(
        loom_runtime_device_group_at(group_, i), shards[i], &executions_[i]));
  }
  std::vector<loom_runtime_exchange_shard_t> plan(shard_count);
  for (iree_host_size_t i = 0; i < shard_count; ++i) {
    iree_hal_buffer_t* buffer = nullptr;
    IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
        loom_runtime_pool_storage(shards[i]),
        iree_hal_make_pool_reservation_request(
            kTimedReceiveOffset + kTimedExchangeBytes, 256),
        iree_infinite_timeout(), &buffer));
    owned_buffers_.push_back(buffer);
    plan[i] = {
        .device_index = (uint32_t)(i % kMemberCount),
        .source = buffer,
        .source_offset = 0,
        .target = buffer,
        .target_offset = kTimedReceiveOffset,
    };
    FillThrough(i % kMemberCount, buffer, kTimedReceiveOffset, 0xDEADBEEFu,
                kTimedExchangeBytes);
  }
  loom_runtime_exchange_t* exchange = nullptr;
  IREE_ASSERT_OK(loom_runtime_exchange_create(
      group_, flags, shard_count, plan.data(), kTimedExchangeBytes, &exchange));
  exchanges_.push_back(exchange);

  // Publishes a fresh pattern per shard, so a wait that fired without
  // observing its producer leaves a pattern this verification can name.
  auto publish = [&](uint32_t generation) {
    for (iree_host_size_t i = 0; i < shard_count; ++i) {
      FillThrough(i % kMemberCount, plan[i].source, plan[i].source_offset,
                  generation + (uint32_t)i, kTimedExchangeBytes);
    }
  };
  // Checks every word of every received region and every flag against the
  // value the sense that just ran must have left there.
  auto verify = [&](uint32_t generation, uint32_t sense, const char* where,
                    int rep) {
    for (iree_host_size_t i = 0; i < shard_count; ++i) {
      const iree_host_size_t next = (i + 1) % shard_count;
      std::vector<uint32_t> received(kTimedExchangeWords, 0u);
      DownloadThrough(next % kMemberCount, plan[next].target,
                      plan[next].target_offset, received.data(),
                      kTimedExchangeBytes);
      iree_host_size_t wrong = 0;
      uint32_t first_wrong = 0;
      for (uint32_t word : received) {
        if (word != generation + (uint32_t)i) {
          if (!wrong) {
            first_wrong = word;
          }
          ++wrong;
        }
      }
      ASSERT_EQ(wrong, 0u) << where << " rep " << rep << " shard " << i << ": "
                           << wrong << " of " << received.size()
                           << " words wrong, first " << first_wrong << " not "
                           << (generation + (uint32_t)i);
      uint32_t flag = 0xFFFFFFFFu;
      DownloadThrough(0, loom_runtime_exchange_flags(exchange),
                      loom_runtime_pool_flag_offset(i), &flag, sizeof(flag));
      ASSERT_EQ(flag, loom_runtime_exchange_flag_value(exchange, i, sense))
          << where << " rep " << rep << " flag slot " << i;
    }
  };

  fprintf(stderr,
          "\n[xchg] ==== %" PRIhsz " shards over %" PRIhsz
          " cards, payload %" PRIdsz " B, one submission per shard ====\n",
          shard_count, kMemberCount, kTimedExchangeBytes);

  // An exact-match wait cannot be satisfied by a value that is merely large
  // enough, so a step whose predecessor has not published blocks instead of
  // copying a payload nobody wrote. Holding the last slot at the opposite sense
  // is exactly the "ran ahead" case, and the exchange only retires once that
  // slot is corrected.
  {
    const uint32_t wrong_sense = 1u;
    FillThrough(plan[0].device_index, loom_runtime_exchange_flags(exchange),
                loom_runtime_pool_flag_offset(shard_count - 1), wrong_sense,
                sizeof(uint32_t));
    publish(0x11110000u);
    uint32_t sense = 0xFFFFFFFFu;
    IREE_ASSERT_OK(loom_runtime_exchange_submit(exchange, &sense));
    ASSERT_EQ(sense, 0u);
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_DEADLINE_EXCEEDED,
        loom_runtime_exchange_await(exchange, iree_make_timeout_ms(200)));
    const uint32_t right_sense = 0u;
    FillThrough(plan[0].device_index, loom_runtime_exchange_flags(exchange),
                loom_runtime_pool_flag_offset(shard_count - 1), right_sense,
                sizeof(uint32_t));
    IREE_ASSERT_OK(
        loom_runtime_exchange_await(exchange, iree_make_timeout_ms(30000)));
    verify(0x11110000u, sense, "exact-match release", 0);
    if (HasFatalFailure()) {
      return;
    }
    fprintf(stderr,
            "[xchg] exact-match wait blocked on the opposite sense and "
            "retired once it was corrected\n");
  }

  // Correctness before cost: single exchanges, each with its own pattern.
  for (int rep = 0; rep < 8; ++rep) {
    const uint32_t generation = 0x20000000u + (uint32_t)rep * 0x100u;
    publish(generation);
    uint32_t sense = 0xFFFFFFFFu;
    IREE_ASSERT_OK(loom_runtime_exchange_submit(exchange, &sense));
    IREE_ASSERT_OK(
        loom_runtime_exchange_await(exchange, iree_make_timeout_ms(30000)));
    verify(generation, sense, "depth 1 correctness", rep);
    if (HasFatalFailure()) {
      return;
    }
  }

  // Two passes per depth, because the verification that makes a figure
  // trustworthy is itself device work. "verified" publishes a fresh pattern and
  // checks every received word and flag around every single chain, which pushes
  // transfers through the same queues and flag pages between chains and costs
  // the exchange about a microsecond. "chain" publishes once and runs the
  // chains back to back, verifying at the end, which is the cost a serving
  // decode step actually pays. Both are reported; neither is the whole story
  // alone.
  struct Pass {
    const char* label;
    bool every_rep;
  };
  const std::array<Pass, 2> kPasses = {Pass{"verified", true},
                                       Pass{"chain", false}};

  fprintf(stderr, "[xchg] %8s %5s | %5s | %12s %12s %12s | %10s %10s | %5s\n",
          "pass", "depth", "iters", "chain med", "chain min", "chain max",
          "per-xchg", "submit/x", "load");
  for (const Pass& pass : kPasses) {
    for (int depth : kDepths) {
      const uint32_t generation =
          0x30000000u + (uint32_t)depth * 0x10000u + (pass.every_rep ? 0u : 8u);
      std::vector<int64_t> samples;
      std::vector<int64_t> submitted;
      samples.reserve(kIterations);
      submitted.reserve(kIterations);
      uint32_t sense = 0xFFFFFFFFu;
      if (!pass.every_rep) {
        publish(generation);
      }
      for (int rep = 0; rep < kWarmup + kIterations; ++rep) {
        if (pass.every_rep) {
          publish(generation + (uint32_t)rep * 0x10u);
        }
        const iree_time_t started = iree_time_now();
        for (int step = 0; step < depth; ++step) {
          IREE_ASSERT_OK(loom_runtime_exchange_submit(exchange, &sense));
        }
        // The host clock once the last submission has returned, so the device
        // residue left after the host stops issuing is separable from the host
        // cost of issuing the chain in the first place.
        const iree_time_t issued = iree_time_now();
        IREE_ASSERT_OK(
            loom_runtime_exchange_await(exchange, iree_make_timeout_ms(60000)));
        const iree_time_t finished = iree_time_now();
        if (rep >= kWarmup) {
          samples.push_back((int64_t)(finished - started));
          submitted.push_back((int64_t)(issued - started));
        }
        if (pass.every_rep) {
          verify(generation + (uint32_t)rep * 0x10u, sense, pass.label, rep);
          if (HasFatalFailure()) {
            return;
          }
        }
      }
      if (!pass.every_rep) {
        verify(generation, sense, pass.label, kWarmup + kIterations - 1);
        if (HasFatalFailure()) {
          return;
        }
      }
      std::sort(samples.begin(), samples.end());
      std::sort(submitted.begin(), submitted.end());
      const int64_t median = samples[samples.size() / 2];
      const int64_t submit_median = submitted[submitted.size() / 2];
      fprintf(stderr,
              "[xchg] %8s %5d | %5zu | %12lld %12lld %12lld | %10.2f %10.2f | "
              "%5.2f\n",
              pass.label, depth, samples.size(), (long long)median,
              (long long)samples.front(), (long long)samples.back(),
              (double)median / depth / 1000.0,
              (double)submit_median / depth / 1000.0, LoadAverage());
      fprintf(stderr,
              "[xchg-csv] %" PRIhsz ",%s,%d,%zu,%lld,%lld,%lld,%lld,%.2f\n",
              shard_count, pass.label, depth, samples.size(), (long long)median,
              (long long)samples.front(), (long long)samples.back(),
              (long long)submit_median, LoadAverage());
    }
  }
  fprintf(stderr, "[xchg] ==== END ====\n");
}

// Per-exchange cost of the two-shard ring, one shard per card. This is the
// shape a two-way tensor-parallel decode step issues, and the depths are the
// number of exchanges one step performs.
TEST_F(DeviceGroupTest, ExchangeChainCostOverTwoShards) {
  MeasureExchangeChain(2);
}

// The same chain with two shards packed onto each card, which doubles the ring
// length without adding a waiter to either device.
TEST_F(DeviceGroupTest, ExchangeChainCostOverFourShards) {
  MeasureExchangeChain(4);
}

// ---------------------------------------------------------------------------
// Peer access to BUDGETED spanning-pool storage.
//
// The shard-set cases above prove peer transfer and peer dispatch access over
// a spanning storage set, but that set is created through create_pool_shards:
// fixed backing, no budget, placement chosen internally. A serving deployment
// instead declares each bulk pool itself with an explicit DEVICE placement,
// elastic backing and a memory_bytes budget. The probe below holds the payload
// and the peer read fixed and varies only membership, backing, budget and the
// declared placement, so a refusal names which of those it belongs to rather
// than being attributed to volume.
// ---------------------------------------------------------------------------

// Stage label and status text of one refused probe stage. Consumes |status|.
std::string DescribeStage(const char* stage, iree_status_t status) {
  std::string text(stage);
  text.append(": ");
  char* buffer = nullptr;
  iree_host_size_t length = 0;
  iree_allocator_t allocator = iree_allocator_system();
  if (iree_status_to_string(status, &allocator, &buffer, &length)) {
    // The driver's own refusal is the measurement; its stack is not, and a
    // stack per probe would bury the table it belongs to.
    std::string full(buffer, length);
    const size_t stack = full.find("; stack:");
    text.append(stack == std::string::npos ? full : full.substr(0, stack));
    iree_allocator_free(allocator, buffer);
  } else {
    text.append(iree_status_code_string(iree_status_code(status)));
  }
  iree_status_ignore(status);
  return text;
}

// One DRM node's counter in MiB, or -1 when the node does not expose it.
long long CardCounter(int card, const char* counter) {
  char path[160];
  snprintf(path, sizeof(path), "/sys/class/drm/card%d/device/%s", card,
           counter);
  FILE* file = fopen(path, "r");
  if (!file) return -1;
  unsigned long long used = 0;
  const bool read = fscanf(file, "%llu", &used) == 1;
  fclose(file);
  return read ? (long long)(used / (1024ull * 1024ull)) : -1;
}

// Per-card native accounting, read from each DRM node this host exposes. A
// declared placement is an application coordinate; VRAM is the only
// observation that says which physical card the backing reached. GTT is
// reported beside it because that is where a peer-imported allocation lands on
// cards with no shared memory fabric, so a card paying for a peer's storage
// shows up here and nowhere in its own VRAM.
std::string VramUsage() {
  std::string text;
  for (int card = 0; card < 8; ++card) {
    const long long vram = CardCounter(card, "mem_info_vram_used");
    if (vram < 0) continue;
    const long long gtt = CardCounter(card, "mem_info_gtt_used");
    char line[96];
    snprintf(line, sizeof(line), "card%d[vram=%lldMiB gtt=%lldMiB] ", card,
             vram, gtt);
    text.append(line);
  }
  return text;
}

std::string DeviceGroupTest::ProbePool(const char* name, uint64_t device_mask,
                                       iree_host_size_t placement,
                                       iree_host_size_t reader, bool elastic,
                                       uint64_t memory_limit,
                                       iree_device_size_t bytes) {
  loom_runtime_pool_options_t options = {
      .elastic = elastic,
      .weight_slab_size = kSlabBytes,
      .state_slab_size = kSlabBytes,
      .memory_limit = memory_limit,
  };
  options.placement.kind = LOOM_RUNTIME_POOL_PLACEMENT_DEVICE;
  options.placement.ordinal = (uint32_t)placement;
  loom_runtime_pool_t* pool = nullptr;
  iree_status_t status = loom_runtime_device_group_create_pool(
      group_, {iree_make_cstring_view(name), device_mask}, &options, &pool);
  if (!iree_status_is_ok(status)) {
    return DescribeStage("create", status);
  }

  std::string failure;
  // The storage half of peer access, asked of the created pool exactly as the
  // shard-set case asks it: every member's transfer family moves these bytes
  // and every member's dispatch family binds them.
  for (iree_host_size_t member = 0; member < 2 && failure.empty(); ++member) {
    if (!(device_mask & (UINT64_C(1) << member))) continue;
    auto* device = loom_runtime_device_group_at(group_, member);
    status = iree_hal_pool_validate_family_usage(
        loom_runtime_pool_storage(pool),
        iree_hal_queue_family(loom_runtime_device_transfer_queue(device)),
        IREE_HAL_BUFFER_USAGE_TRANSFER);
    if (!iree_status_is_ok(status)) {
      failure = DescribeStage("qualify-transfer", status);
      break;
    }
    status = iree_hal_pool_validate_family_usage(
        loom_runtime_pool_storage(pool),
        iree_hal_queue_family(loom_runtime_device_dispatch_queue(device)),
        IREE_HAL_BUFFER_USAGE_STORAGE);
    if (!iree_status_is_ok(status)) {
      failure = DescribeStage("qualify-storage", status);
    }
  }

  fprintf(stderr, "[probe]   %-18s before-commit %s\n", name,
          VramUsage().c_str());

  // Storage is acquired the way the declared backing acquires it: an elastic
  // pool through a virtual reservation and an explicit commit, which is the
  // path a materializing parameter bank takes, and a fixed pool through one
  // pool allocation.
  loom_runtime_virtual_buffer_t* reservation = nullptr;
  loom_runtime_storage_statistics_t statistics = {};
  iree_hal_buffer_t* buffer = nullptr;
  if (failure.empty()) {
    if (elastic) {
      status = loom_runtime_virtual_buffer_allocate(
          loom_runtime_pool_memory(pool),
          loom_runtime_pool_weight_geometry(pool), bytes, 4096, &statistics,
          &reservation);
      if (!iree_status_is_ok(status)) {
        failure = DescribeStage("reserve", status);
      } else {
        status = loom_runtime_virtual_buffer_commit(reservation, 0, bytes);
        if (!iree_status_is_ok(status)) {
          failure = DescribeStage("commit", status);
        } else {
          buffer = loom_runtime_virtual_buffer_handle(reservation);
        }
      }
    } else {
      status = iree_hal_pool_allocate_buffer(
          loom_runtime_pool_storage(pool),
          iree_hal_make_pool_reservation_request(bytes, 4096),
          iree_infinite_timeout(), &buffer);
      if (!iree_status_is_ok(status)) {
        failure = DescribeStage("allocate", status);
      }
    }
  }

  fprintf(stderr, "[probe]   %-18s after-commit  %s\n", name,
          VramUsage().c_str());

  // Independent timelines on the placement and reading devices, both against
  // this one pool, so the read crosses cards without a second pool mediating.
  const iree_host_size_t members[2] = {placement, reader};
  for (int i = 0; i < 2 && failure.empty(); ++i) {
    if (executions_[members[i]]) continue;
    status = loom_runtime_device_create_execution(
        loom_runtime_device_group_at(group_, members[i]), pool,
        &executions_[members[i]]);
    if (!iree_status_is_ok(status)) {
      failure = DescribeStage("execution", status);
    }
  }

  // First and last word of the reservation, so a reservation whose tail slab
  // never materialized is caught rather than reported as a pass.
  const iree_device_size_t offsets[2] = {
      0, bytes >= 2 * sizeof(uint32_t)
             ? (iree_device_size_t)(bytes - sizeof(uint32_t))
             : 0};
  for (int i = 0; i < 2 && failure.empty(); ++i) {
    const uint32_t pattern = 0xA5A50000u + (uint32_t)i;
    status = TryFillThrough(executions_[placement], buffer, offsets[i], pattern,
                            sizeof(pattern));
    if (!iree_status_is_ok(status)) {
      failure = DescribeStage("fill", status);
      break;
    }
    uint32_t observed = 0;
    status = TryDownloadThrough(executions_[reader], buffer, offsets[i],
                                &observed, sizeof(observed));
    if (!iree_status_is_ok(status)) {
      failure = DescribeStage("peer-read", status);
      break;
    }
    if (observed != pattern) {
      char text[160];
      snprintf(text, sizeof(text),
               "verify: offset %lld read 0x%08x, expected 0x%08x",
               (long long)offsets[i], observed, pattern);
      failure.assign(text);
    }
  }

  // Every probe retires its own resources; the group keeps the pool, which
  // holds no backing once the reservation is freed.
  for (iree_host_size_t member = 0; member < 2; ++member) {
    if (!executions_[member]) continue;
    IREE_EXPECT_OK(loom_runtime_execution_drain(executions_[member]));
    loom_runtime_execution_release(executions_[member]);
    executions_[member] = nullptr;
  }
  if (!elastic) {
    iree_hal_buffer_release(buffer);
  }
  if (reservation) {
    IREE_EXPECT_OK(loom_runtime_virtual_buffer_free(reservation));
  }
  fprintf(stderr, "[probe]   %-18s after-free    %s\n", name,
          VramUsage().c_str());
  return failure.empty() ? std::string("ok") : failure;
}

// Skips unless both cards can own an explicit allocation domain, which every
// placement case here requires.
#define LOOM_PROBE_REQUIRE_PLACEMENT(count)                     \
  for (iree_host_size_t i = 0; i < (count); ++i) {              \
    const uint32_t node = PhysicalNode(i);                      \
    if (node == IREE_HAL_TOPOLOGY_NODE_ORDINAL_INVALID ||       \
        !PlacementIsEnforceable(i, node)) {                     \
      GTEST_SKIP() << "group device " << i                      \
                   << " cannot own a pool's allocation domain"; \
    }                                                           \
  }

// Which physical card a declared DEVICE placement actually lands its backing
// on. The pool is device-local, so no peer route is involved and only the
// placement selector varies; a card whose own accounting does not move did
// not receive the payload.
TEST_F(DeviceGroupTest, DeclaredPlacementLandsBackingOnTheNamedCard) {
  constexpr iree_host_size_t kMemberCount = 2;
  std::vector<std::string> names;
  CreateGroup(MemberUris(kMemberCount), &names);
  LOOM_PROBE_REQUIRE_PLACEMENT(kMemberCount)
  const iree_device_size_t bytes = 2048ull * 1024 * 1024;
  fprintf(stderr, "\n[probe] ==== device-local placement, %lld MiB ====\n",
          (long long)(bytes / (1024 * 1024)));
  for (iree_host_size_t ordinal = 0; ordinal < kMemberCount; ++ordinal) {
    char name[32];
    snprintf(name, sizeof(name), "local-device%d", (int)ordinal);
    fprintf(stderr, "[probe] placement=device%d node=%u uri=%s\n",
            (int)ordinal, PhysicalNode(ordinal),
            MemberUris(kMemberCount)[ordinal].c_str());
    const std::string outcome =
        ProbePool(name, UINT64_C(1) << ordinal, ordinal, ordinal, true,
                  bytes + (64ull << 20), bytes);
    fprintf(stderr, "[probe] placement=device%d -> %s\n", (int)ordinal,
            outcome.c_str());
  }
  fprintf(stderr, "[probe] ==== END ====\n");
}

// Membership, backing and budget varied independently at one small payload.
// The device-local rows establish that each backing materializes and verifies
// at all on this host; the spanning rows add only the peer read.
TEST_F(DeviceGroupTest, BudgetedSpanningPoolPeerAccessByDeclaration) {
  constexpr iree_host_size_t kMemberCount = 2;
  std::vector<std::string> names;
  CreateGroup(MemberUris(kMemberCount), &names);
  LOOM_PROBE_REQUIRE_PLACEMENT(kMemberCount)
  constexpr iree_device_size_t kProbeBytes = 4 * 1024 * 1024;
  constexpr uint64_t kBudget = 64 * 1024 * 1024;
  struct Case {
    const char* name;
    uint64_t mask;
    iree_host_size_t reader;
    bool elastic;
    uint64_t limit;
  };
  const Case cases[] = {
      {"local-fixed-unbudget", 1, 0, false, 0},
      {"local-elastic-unbudget", 1, 0, true, 0},
      {"local-elastic-budget", 1, 0, true, kBudget},
      {"span-fixed-unbudget", 3, 1, false, 0},
      {"span-elastic-unbudget", 3, 1, true, 0},
      {"span-elastic-budget", 3, 1, true, kBudget},
  };
  fprintf(stderr,
          "\n[probe] ==== placement=device0 payload=%lld B budget=%lld B "
          "====\n",
          (long long)kProbeBytes, (long long)kBudget);
  for (const auto& probe : cases) {
    const std::string outcome = ProbePool(probe.name, probe.mask, 0,
                                          probe.reader, probe.elastic,
                                          probe.limit, kProbeBytes);
    fprintf(stderr, "[probe] %-24s mask=%llu reader=%d elastic=%d budget=%-10llu -> %s\n",
            probe.name, (unsigned long long)probe.mask, (int)probe.reader,
            probe.elastic ? 1 : 0, (unsigned long long)probe.limit,
            outcome.c_str());
    EXPECT_EQ(outcome, "ok") << probe.name;
  }
  fprintf(stderr, "[probe] ==== END ====\n");
}

// One spanning, elastic, budgeted declaration at the payload named by
// LOOM_PROBE_BYTES, so each size is measured in its own process and no earlier
// size's backing is still accounted when the next one is asked for.
TEST_F(DeviceGroupTest, BudgetedSpanningPoolPeerAccessAtRequestedSize) {
  const char* requested = getenv("LOOM_PROBE_BYTES");
  if (!requested) {
    GTEST_SKIP() << "set LOOM_PROBE_BYTES to the payload to probe";
  }
  const unsigned long long bytes = strtoull(requested, nullptr, 0);
  ASSERT_GT(bytes, 0u);
  constexpr iree_host_size_t kMemberCount = 2;
  std::vector<std::string> names;
  CreateGroup(MemberUris(kMemberCount), &names);
  LOOM_PROBE_REQUIRE_PLACEMENT(kMemberCount)
  const char* placement_text = getenv("LOOM_PROBE_PLACEMENT");
  const iree_host_size_t placement =
      placement_text ? (iree_host_size_t)strtoul(placement_text, nullptr, 0)
                     : 0;
  // LOOM_PROBE_MASK=local isolates the declaration to its placement device, so
  // the same payload is measured with and without a peer in the scope.
  const char* mask_text = getenv("LOOM_PROBE_MASK");
  const bool local = mask_text && strcmp(mask_text, "local") == 0;
  const uint64_t device_mask = local ? (UINT64_C(1) << placement) : UINT64_C(3);
  const iree_host_size_t reader =
      local ? placement : (placement + 1) % kMemberCount;
  const uint64_t limit = bytes + (64ull << 20);
  fprintf(stderr,
          "\n[sweep] ==== %s elastic budgeted, placement=device%d "
          "reader=device%d payload=%llu MiB budget=%llu MiB ====\n",
          local ? "device-local" : "spanning", (int)placement, (int)reader,
          (unsigned long long)(bytes >> 20),
          (unsigned long long)(limit >> 20));
  const iree_time_t started = iree_time_now();
  const std::string outcome =
      ProbePool("sweep", device_mask, placement, reader, true, limit,
                (iree_device_size_t)bytes);
  fprintf(stderr, "[sweep] %8llu MiB %6lld ms -> %s\n",
          (unsigned long long)(bytes >> 20),
          (long long)((iree_time_now() - started) / 1000000),
          outcome.c_str());
  fprintf(stderr, "[sweep] ==== END ====\n");
}

// Exactly /root/tp-devices-span18.json's shape, held simultaneously: one
// budgeted pool per card, each spanning both cards, each placed on its own
// card. A serving deployment's two bulk shard pools coexist, so a limit that
// only one of them can satisfy is invisible to a probe that holds one at a
// time. Payload comes from LOOM_PROBE_PAIR_BYTES so each size is measured in
// its own process.
TEST_F(DeviceGroupTest, TwoSpanningBudgetedPoolsOnePerCard) {
  const char* requested = getenv("LOOM_PROBE_PAIR_BYTES");
  if (!requested) {
    GTEST_SKIP() << "set LOOM_PROBE_PAIR_BYTES to the per-pool payload";
  }
  const unsigned long long bytes = strtoull(requested, nullptr, 0);
  ASSERT_GT(bytes, 0u);
  constexpr iree_host_size_t kMemberCount = 2;
  std::vector<std::string> names;
  CreateGroup(MemberUris(kMemberCount), &names);
  LOOM_PROBE_REQUIRE_PLACEMENT(kMemberCount)
  const uint64_t limit = bytes + (64ull << 20);
  fprintf(stderr,
          "\n[pair] ==== two spanning budgeted pools, %llu MiB payload / "
          "%llu MiB budget each ====\n",
          (unsigned long long)(bytes >> 20),
          (unsigned long long)(limit >> 20));
  fprintf(stderr, "[pair] start           %s\n", VramUsage().c_str());

  std::array<loom_runtime_pool_t*, kMemberCount> pools = {};
  std::array<loom_runtime_virtual_buffer_t*, kMemberCount> owned = {};
  std::array<loom_runtime_storage_statistics_t, kMemberCount> accounting = {};
  std::array<iree_hal_buffer_t*, kMemberCount> payload = {};
  std::string failure;

  for (iree_host_size_t i = 0; i < kMemberCount && failure.empty(); ++i) {
    char name[32];
    snprintf(name, sizeof(name), "shard.%d", (int)i);
    loom_runtime_pool_options_t options = {
        .elastic = true,
        .weight_slab_size = kSlabBytes,
        .state_slab_size = kSlabBytes,
        .memory_limit = limit,
    };
    options.placement.kind = LOOM_RUNTIME_POOL_PLACEMENT_DEVICE;
    options.placement.ordinal = (uint32_t)i;
    iree_status_t status = loom_runtime_device_group_create_pool(
        group_, {iree_make_cstring_view(name), UINT64_C(3)}, &options,
        &pools[i]);
    if (!iree_status_is_ok(status)) {
      failure = DescribeStage("create", status);
      break;
    }
    status = loom_runtime_virtual_buffer_allocate(
        loom_runtime_pool_memory(pools[i]),
        loom_runtime_pool_weight_geometry(pools[i]),
        (iree_device_size_t)bytes, 4096, &accounting[i], &owned[i]);
    if (!iree_status_is_ok(status)) {
      failure = DescribeStage("reserve", status);
      break;
    }
    status = loom_runtime_virtual_buffer_commit(owned[i], 0,
                                                (iree_device_size_t)bytes);
    fprintf(stderr, "[pair] shard.%d committed %s\n", (int)i,
            VramUsage().c_str());
    if (!iree_status_is_ok(status)) {
      char stage[32];
      snprintf(stage, sizeof(stage), "commit shard.%d", (int)i);
      failure = DescribeStage(stage, status);
      break;
    }
    payload[i] = loom_runtime_virtual_buffer_handle(owned[i]);
  }

  // Each shard is written on its own card and read back through the other
  // card's queue, which is the access the spanning membership exists for.
  for (iree_host_size_t i = 0; i < kMemberCount && failure.empty(); ++i) {
    iree_status_t status = loom_runtime_device_create_execution(
        loom_runtime_device_group_at(group_, i), pools[i], &executions_[i]);
    if (!iree_status_is_ok(status)) {
      failure = DescribeStage("execution", status);
    }
  }
  for (iree_host_size_t i = 0; i < kMemberCount && failure.empty(); ++i) {
    const iree_host_size_t peer = (i + 1) % kMemberCount;
    const iree_device_size_t offsets[2] = {
        0, (iree_device_size_t)(bytes - sizeof(uint32_t))};
    for (int k = 0; k < 2 && failure.empty(); ++k) {
      const uint32_t pattern = 0x5A5A0000u + (uint32_t)(i * 2 + k);
      iree_status_t status = TryFillThrough(executions_[i], payload[i],
                                            offsets[k], pattern,
                                            sizeof(pattern));
      if (!iree_status_is_ok(status)) {
        failure = DescribeStage("fill", status);
        break;
      }
      uint32_t observed = 0;
      status = TryDownloadThrough(executions_[peer], payload[i], offsets[k],
                                  &observed, sizeof(observed));
      if (!iree_status_is_ok(status)) {
        failure = DescribeStage("peer-read", status);
        break;
      }
      if (observed != pattern) {
        char text[160];
        snprintf(text, sizeof(text),
                 "verify shard.%d offset %lld read 0x%08x expected 0x%08x",
                 (int)i, (long long)offsets[k], observed, pattern);
        failure.assign(text);
      }
    }
  }

  fprintf(stderr, "[pair] both held      %s\n", VramUsage().c_str());
  fprintf(stderr, "[pair] %llu MiB each -> %s\n",
          (unsigned long long)(bytes >> 20),
          failure.empty() ? "ok" : failure.c_str());

  for (iree_host_size_t i = 0; i < kMemberCount; ++i) {
    if (!executions_[i]) continue;
    IREE_EXPECT_OK(loom_runtime_execution_drain(executions_[i]));
    loom_runtime_execution_release(executions_[i]);
    executions_[i] = nullptr;
  }
  for (iree_host_size_t i = 0; i < kMemberCount; ++i) {
    if (owned[i]) {
      IREE_EXPECT_OK(loom_runtime_virtual_buffer_free(owned[i]));
    }
  }
  fprintf(stderr, "[pair] after free     %s\n", VramUsage().c_str());
  fprintf(stderr, "[pair] ==== END ====\n");
}

}  // namespace
