// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Cross-device conformance for two physical RDNA GPUs in one device group.
//
// Every case here needs a producer and a consumer on DIFFERENT physical GPUs.
// Two queues of one device, or two device handles for one endpoint, do not
// satisfy that condition; the runner establishes the physical relationship by
// reserving both cards and assigning them with HAL_AMD_GPU_ASSIGNMENT or
// HAL_VISIBLE_RDNA_DEVICES (runtime/src/iree/hal/driver/amd/README.md), the
// same way //libamdf/cts/gpu/peer passes exact endpoint identities. The target
// declares libamdf.resource.amd_gpu_peers so single-GPU profiles never admit
// it, and the fixture skips when fewer than two RDNA endpoints are visible.
//
// The contract these cases pin down, which is not covered anywhere else:
//
//   iree_hal_queue_copy works between two physical GPUs, and the gate is
//   ALLOCATION time, not submission time. Both buffers must come from a pool
//   whose iree_hal_pool_scope_t names a transfer-capable queue family from
//   every participating device. A single-device-scoped buffer is refused with
//   PERMISSION_DENIED (iree/hal/memory_scope.c, buffer family validation) and
//   there is no host-staging fallback.
//
// The peer topology edge is deliberately not part of that gate: these cards
// advertise no peer capabilities at all and the copy still succeeds, because
// the copy path never consults the edge. BarePeerEdgeStillAdmitsCopy pins that
// pairing so neither half is "fixed" on its own.

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "iree/async/frontier_tracker.h"
#include "iree/async/util/proactor_pool.h"
#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/cts/util/test_base.h"
#include "iree/hal/driver/amd/registration/driver_module.h"
#include "iree/hal/virtual_buffer.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace iree::hal::amd::cts {
namespace {

using iree::hal::cts::Ref;

// Smallest payload that still crosses a transfer descriptor on both cards.
// Cases allocate nothing larger so both GPUs stay effectively idle.
constexpr iree_device_size_t kPayloadSize = 4096;
constexpr iree_host_size_t kWordCount = kPayloadSize / sizeof(uint32_t);
constexpr int kDeviceCount = 2;

//===----------------------------------------------------------------------===//
// Suite-wide peer devices
//===----------------------------------------------------------------------===//

// Two physical GPUs, their sealed group, and one transfer queue each, opened
// once per process and borrowed by every case.
//
// Native GPU activation belongs to the process: activating an endpoint this
// process already holds fails FAILED_PRECONDITION (libamdf reports the native
// EBUSY), so a per-case SetUp cannot reopen either card. Single-device CTS
// solves this with CachedBackendResources in
// runtime/src/iree/hal/cts/util/test_base.h, and amd/cts/execution_test.cc
// keeps one canonical native instance across its parameterizations. A
// cross-device group cannot reuse either one: CtsTestBase builds its group
// with iree_hal_device_group_create_from_device from a single device. This
// holder is the same mechanism for a two-device group, released by a static
// destructor exactly as the process fabric in
// runtime/src/iree/hal/driver/amd/gpu/cts/test_device.cc does.
struct PeerDevices {
  PeerDevices() { Open(); }

  ~PeerDevices() {
    for (auto& device : devices) {
      device.reset();
    }
    group.reset();
    iree_async_frontier_tracker_release(tracker);
    iree_async_proactor_pool_release(proactors);
    iree_hal_driver_release(driver);
    iree_hal_driver_registry_free(registry);
    iree_status_free(status);
  }

  // Opens both endpoints and seals the group. Reports an unmet precondition
  // through |skip_reason| and a real failure through |status|.
  void Open() {
    status =
        iree_hal_driver_registry_allocate(iree_allocator_system(), &registry);
    if (iree_status_is_ok(status)) {
      status = iree_hal_amd_driver_module_register(registry);
    }
    if (iree_status_is_ok(status)) {
      iree_status_t acquired = iree_hal_driver_registry_acquire_driver(
          registry, IREE_SV("rdna"), &driver);
      if (!iree_status_is_ok(acquired)) {
        // An absent driver is an unmet precondition, not a failure: the same
        // binary builds on machines with no AMD GPU support compiled in.
        skip_reason =
            "no rdna driver: " +
            iree::hal::cts::FormatSkipStatus(iree::Status(std::move(acquired)));
        return;
      }
    }
    if (!iree_status_is_ok(status)) {
      return;
    }

    iree_host_size_t count = 0;
    iree_hal_device_info_t* infos = nullptr;
    status = iree_hal_driver_query_available_devices(
        driver, IREE_SV("rdna"), iree_allocator_system(), &count, &infos);
    if (!iree_status_is_ok(status)) {
      return;
    }
    std::array<std::string, kDeviceCount> paths;
    for (iree_host_size_t i = 0;
         i < count && i < (iree_host_size_t)kDeviceCount; ++i) {
      paths[i].assign(infos[i].path.data, infos[i].path.size);
    }
    iree_allocator_free(iree_allocator_system(), infos);
    if (count < (iree_host_size_t)kDeviceCount) {
      skip_reason =
          "requires two visible rdna endpoints on distinct physical GPUs, "
          "found " +
          std::to_string(count);
      return;
    }
    // Distinct enumeration paths are necessary but not sufficient for distinct
    // physical packaging; PoolPlacementIsPerPhysicalDevice establishes the
    // physical relationship from the backing identities themselves.
    if (paths[0] == paths[1]) {
      skip_reason = "rdna enumeration reported one endpoint twice";
      return;
    }
    enumerated_paths = paths;

    status = iree_async_proactor_pool_create(
        1, nullptr, iree_async_proactor_pool_options_default(),
        iree_allocator_system(), &proactors);
    if (iree_status_is_ok(status)) {
      status = iree_async_frontier_tracker_create(
          iree_async_frontier_tracker_options_default(),
          iree_allocator_system(), &tracker);
    }
    if (!iree_status_is_ok(status)) {
      return;
    }

    for (int i = 0; i < kDeviceCount && iree_status_is_ok(status); ++i) {
      auto params = iree_hal_device_create_params_default();
      params.proactor_pool = proactors;
      params.event_sink = iree_hal_device_event_sink_stderr();
      status = iree_hal_driver_create_device_by_path(
          driver, IREE_SV("rdna"), iree_make_cstring_view(paths[i].c_str()), 0,
          nullptr, &params, iree_allocator_system(), devices[i].out());
    }
    if (!iree_status_is_ok(status)) {
      return;
    }

    iree_hal_device_group_builder_t builder;
    iree_hal_device_group_builder_initialize(&builder, tracker);
    for (int i = 0; i < kDeviceCount && iree_status_is_ok(status); ++i) {
      status = iree_hal_device_group_builder_add_device(&builder, devices[i]);
    }
    if (iree_status_is_ok(status)) {
      status = iree_hal_device_group_builder_finalize(
          &builder, iree_allocator_system(), group.out());
    }
    iree_hal_device_group_builder_deinitialize(&builder);
    if (!iree_status_is_ok(status)) {
      return;
    }

    // Transfer-capable families only: the copy contract under test is a
    // transfer contract, and a provisioned queue is required to submit it.
    for (int i = 0; i < kDeviceCount; ++i) {
      const auto* spec =
          iree_hal_device_spec_queues(iree_hal_device_spec(devices[i]));
      for (iree_host_size_t family = 0; family < spec->family_count; ++family) {
        if (!spec->families[family].provisioned_queue_count) {
          continue;
        }
        if (!iree_all_bits_set(spec->families[family].role_flags,
                               IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_TRANSFER)) {
          continue;
        }
        queues[i] = iree_hal_device_queue(
            devices[i], (iree_hal_queue_family_ordinal_t)family, 0);
        families[i] = iree_hal_device_queue_family(devices[i], family);
        break;
      }
      if (!queues[i] || !families[i]) {
        skip_reason = "rdna device " + std::to_string(i) +
                      " provisions no transfer queue family";
        return;
      }
    }
  }

  // Discovery owners stay alive for the whole process: the registry holds the
  // PROCESS native lifetime that both devices were activated through.
  iree_hal_driver_registry_t* registry = nullptr;
  iree_hal_driver_t* driver = nullptr;
  iree_async_proactor_pool_t* proactors = nullptr;
  iree_async_frontier_tracker_t* tracker = nullptr;
  std::array<Ref<iree_hal_device_t>, kDeviceCount> devices;
  Ref<iree_hal_device_group_t> group;
  // Borrowed transfer lanes and their families, owned by the devices.
  std::array<iree_hal_queue_t*, kDeviceCount> queues = {};
  std::array<const iree_hal_queue_family_t*, kDeviceCount> families = {};
  // Enumeration paths recorded by each case for runner correlation.
  std::array<std::string, kDeviceCount> enumerated_paths;
  // Unmet precondition reported identically by every case.
  std::string skip_reason;
  // Real failure, cloned into each case.
  iree_status_t status = iree_ok_status();
};

PeerDevices& GetPeerDevices() {
  static PeerDevices shared;
  return shared;
}

//===----------------------------------------------------------------------===//
// Fixture
//===----------------------------------------------------------------------===//

class PeerDeviceTest : public ::testing::Test {
 protected:
  void SetUp() override {
    PeerDevices& peers = GetPeerDevices();
    if (!peers.skip_reason.empty()) {
      GTEST_SKIP() << peers.skip_reason;
    }
    IREE_ASSERT_OK(iree_status_clone(peers.status));
    devices_ = {peers.devices[0].get(), peers.devices[1].get()};
    queues_ = peers.queues;
    families_ = peers.families;
    group_ = peers.group.get();
    for (int i = 0; i < kDeviceCount; ++i) {
      RecordProperty("rdna_device_" + std::to_string(i),
                     peers.enumerated_paths[i]);
    }
  }

  // Creates a slab pool whose scope names |family_count| transfer families
  // starting at |first|: {dev0}, {dev1} or {dev0, dev1}.
  iree_status_t CreatePool(int first, int family_count,
                           iree_hal_pool_placement_t placement,
                           Ref<iree_hal_pool_t>* out_pool) {
    iree_hal_pool_family_access_t families[kDeviceCount] = {};
    for (int i = 0; i < family_count; ++i) {
      families[i].family = families_[first + i];
      families[i].usage = IREE_HAL_BUFFER_USAGE_TRANSFER;
    }
    const iree_hal_pool_scope_t scope = {
        .family_count = (iree_host_size_t)family_count,
        .families = families,
    };
    iree_hal_slab_pool_options_t options;
    iree_hal_slab_pool_options_initialize(&options);
    options.placement = placement;
    options.trace_name = IREE_SV("amd.cts.peer");
    return iree_hal_slab_pool_create(group_, scope, &options,
                                     iree_allocator_system(), out_pool->out());
  }

  void Allocate(iree_hal_pool_t* pool, Ref<iree_hal_buffer_t>* out_buffer) {
    IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
        pool, iree_hal_make_pool_reservation_request(kPayloadSize, 256),
        iree_infinite_timeout(), out_buffer->out()));
    ASSERT_NE(out_buffer->get(), nullptr);
  }

  // Runs one queue operation on |device_index| behind a fresh semaphore and
  // joins it, so each case observes the operation's real completion status.
  template <typename Fn>
  iree_status_t Submit(int device_index, Fn&& fn) {
    Ref<iree_hal_semaphore_t> semaphore;
    IREE_RETURN_IF_ERROR(iree_hal_semaphore_create(
        devices_[device_index], IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
        IREE_HAL_SEMAPHORE_FLAG_NONE, semaphore.out()));
    uint64_t payload = 1;
    iree_hal_semaphore_t* signal_semaphore = semaphore.get();
    const iree_hal_semaphore_list_t signal = {1, &signal_semaphore, &payload};
    const iree_hal_semaphore_list_t wait = {0, nullptr, nullptr};
    iree_status_t status = fn(wait, signal);
    if (iree_status_is_ok(status)) {
      status = iree_hal_semaphore_list_wait(signal, iree_infinite_timeout(),
                                            IREE_ASYNC_WAIT_FLAG_NONE);
    }
    return status;
  }

  iree_status_t Fill(int device_index, iree_hal_buffer_t* buffer,
                     uint32_t pattern) {
    return Submit(device_index, [&](auto wait, auto signal) {
      return iree_hal_queue_fill_linear(queues_[device_index], wait, signal,
                                        buffer, 0, kPayloadSize, &pattern,
                                        sizeof(pattern), /*barriers=*/nullptr,
                                        IREE_HAL_FILL_FLAG_NONE);
    });
  }

  iree_status_t Copy(int device_index, iree_hal_buffer_t* source,
                     iree_hal_buffer_t* target) {
    return Submit(device_index, [&](auto wait, auto signal) {
      return iree_hal_queue_copy_linear(queues_[device_index], wait, signal,
                                        source, 0, target, 0, kPayloadSize,
                                        /*barriers=*/nullptr,
                                        IREE_HAL_COPY_FLAG_NONE);
    });
  }

  // Reads |buffer| through |device_index|'s own queue. Crossing the reader to
  // the device that did not run the copy is what establishes cross-device
  // visibility rather than a local echo.
  std::vector<uint32_t> Download(int device_index, iree_hal_buffer_t* buffer) {
    std::vector<uint32_t> words(kWordCount, 0xDEADBEEFu);
    iree_status_t status = Submit(device_index, [&](auto wait, auto signal) {
      return iree_hal_queue_download_linear(queues_[device_index], wait, signal,
                                            buffer, 0, words.data(),
                                            kPayloadSize, /*barriers=*/nullptr);
    });
    IREE_EXPECT_OK(status);
    return words;
  }

  // Topology node naming |device_index|'s physical device, for REQUIRED
  // placement.
  uint32_t PhysicalNodeFor(int device_index) {
    const auto* topology = iree_hal_device_group_topology(group_);
    for (iree_host_size_t i = 0; i < iree_hal_topology_node_count(topology);
         ++i) {
      const auto* node = iree_hal_topology_node_at(topology, i);
      if (node->kind == IREE_HAL_TOPOLOGY_NODE_KIND_PHYSICAL_DEVICE &&
          node->device_ordinal == (uint32_t)device_index) {
        return node->ordinal;
      }
    }
    return IREE_HAL_TOPOLOGY_NODE_ORDINAL_INVALID;
  }

  iree_hal_pool_placement_t RequiredPlacementFor(int device_index) {
    return iree_hal_pool_placement_t{IREE_HAL_POOL_PLACEMENT_REQUIRED,
                                     PhysicalNodeFor(device_index)};
  }

  // Borrowed suite-wide resources, valid for the whole process.
  std::array<iree_hal_device_t*, kDeviceCount> devices_ = {};
  std::array<iree_hal_queue_t*, kDeviceCount> queues_ = {};
  std::array<const iree_hal_queue_family_t*, kDeviceCount> families_ = {};
  iree_hal_device_group_t* group_ = nullptr;
};

//===----------------------------------------------------------------------===//
// Group shape
//===----------------------------------------------------------------------===//

// The fixture's own premise: one group, two logical devices, each a distinct
// physical device with its own memory.
TEST_F(PeerDeviceTest, GroupSpansTwoPhysicalDevices) {
  ASSERT_EQ(iree_hal_device_group_device_count(group_),
            (iree_host_size_t)kDeviceCount);

  const auto* first = iree_hal_device_topology_info(devices_[0]);
  const auto* second = iree_hal_device_topology_info(devices_[1]);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  EXPECT_NE(first->topology_index, second->topology_index);
  EXPECT_EQ(first->topology, iree_hal_device_group_topology(group_));
  EXPECT_EQ(second->topology, iree_hal_device_group_topology(group_));

  // Distinct PHYSICAL_DEVICE nodes are what make REQUIRED placement per card
  // expressible at all; their ordinals are an implementation detail.
  const uint32_t nodes[kDeviceCount] = {PhysicalNodeFor(0), PhysicalNodeFor(1)};
  for (int i = 0; i < kDeviceCount; ++i) {
    EXPECT_NE(nodes[i], IREE_HAL_TOPOLOGY_NODE_ORDINAL_INVALID)
        << "device " << i << " reports no physical device node";
    RecordProperty("physical_node_" + std::to_string(i),
                   std::to_string(nodes[i]));
  }
  EXPECT_NE(nodes[0], nodes[1]);

  // Each card reports its own nonempty memory. Capacities are SKU specific and
  // deliberately unasserted.
  for (int i = 0; i < kDeviceCount; ++i) {
    const auto* memory =
        iree_hal_device_spec_memory(iree_hal_device_spec(devices_[i]));
    ASSERT_NE(memory, nullptr);
    EXPECT_GT(memory->heap_count, 0u) << "device " << i;
    for (iree_host_size_t heap = 0; heap < memory->heap_count; ++heap) {
      EXPECT_GT(memory->heaps[heap].capacity_bytes, 0u)
          << "device " << i << " heap " << heap;
    }
  }
}

//===----------------------------------------------------------------------===//
// The allocation-time gate
//===----------------------------------------------------------------------===//

// Single-device-scoped buffers are refused on BOTH queues, with no host-staged
// fallback: the target keeps its previous contents. This is the error an
// application gets wrong first, so both the code and the refusal site matter.
TEST_F(PeerDeviceTest, SingleDeviceScopedBuffersRefuseCrossDeviceCopy) {
  Ref<iree_hal_pool_t> first_pool;
  Ref<iree_hal_pool_t> second_pool;
  IREE_ASSERT_OK(CreatePool(0, 1, RequiredPlacementFor(0), &first_pool));
  IREE_ASSERT_OK(CreatePool(1, 1, RequiredPlacementFor(1), &second_pool));
  Ref<iree_hal_buffer_t> source;
  Ref<iree_hal_buffer_t> target;
  ASSERT_NO_FATAL_FAILURE(Allocate(first_pool, &source));
  ASSERT_NO_FATAL_FAILURE(Allocate(second_pool, &target));

  IREE_ASSERT_OK(Fill(0, source, 0xAABBCCDDu));
  IREE_ASSERT_OK(Fill(1, target, 0x00000000u));

  for (int device_index = 0; device_index < kDeviceCount; ++device_index) {
    iree::Status refusal(Copy(device_index, source, target));
    EXPECT_THAT(refusal, ::iree::testing::status::StatusIs(
                             iree::StatusCode::kPermissionDenied))
        << "queue " << device_index << ": " << refusal.ToString();
    // The message names the gate: family admission against the buffer's
    // memory scope, decided when the buffer was allocated.
    EXPECT_THAT(refusal.ToString(),
                ::testing::HasSubstr(
                    "queue family is outside the buffer memory scope"));
  }

  // No implicit host staging ran behind the refusal.
  const std::vector<uint32_t> observed = Download(1, target);
  EXPECT_EQ(observed, std::vector<uint32_t>(kWordCount, 0x00000000u));
}

// The sanctioned route: both allocations are scoped to a transfer family from
// both devices, and the copy then moves bytes between two physical GPUs in
// either direction. The reader is always the device that did not run the copy.
TEST_F(PeerDeviceTest, GroupScopedBuffersCopyAcrossDevices) {
  Ref<iree_hal_pool_t> first_pool;
  Ref<iree_hal_pool_t> second_pool;
  IREE_ASSERT_OK(
      CreatePool(0, kDeviceCount, RequiredPlacementFor(0), &first_pool));
  IREE_ASSERT_OK(
      CreatePool(0, kDeviceCount, RequiredPlacementFor(1), &second_pool));
  Ref<iree_hal_buffer_t> first;
  Ref<iree_hal_buffer_t> second;
  ASSERT_NO_FATAL_FAILURE(Allocate(first_pool, &first));
  ASSERT_NO_FATAL_FAILURE(Allocate(second_pool, &second));

  // Card 0 writes, card 0 copies, card 1 reads.
  IREE_ASSERT_OK(Fill(0, first, 0x11223344u));
  IREE_ASSERT_OK(Fill(1, second, 0x00000000u));
  IREE_ASSERT_OK(Copy(0, first, second));
  EXPECT_EQ(Download(1, second),
            std::vector<uint32_t>(kWordCount, 0x11223344u));

  // Reverse: card 1 writes, card 1 copies, card 0 reads.
  IREE_ASSERT_OK(Fill(1, second, 0x55667788u));
  IREE_ASSERT_OK(Copy(1, second, first));
  EXPECT_EQ(Download(0, first), std::vector<uint32_t>(kWordCount, 0x55667788u));
}

// Surprising but correct, and the reason this file exists: the peer edge
// between these cards is bare, and the cross-device copy succeeds anyway
// because queue copy admission consults the buffers' memory scope, never the
// topology edge.
//
// The edge expectations below are the recorded baseline for a pair of cards
// with no peer interconnect. Hardware with a real peer link reports more and
// must update them - but the copy expectation must keep passing either way,
// and neither half may be "corrected" alone.
TEST_F(PeerDeviceTest, BarePeerEdgeStillAdmitsCopy) {
  const auto* topology = iree_hal_device_group_topology(group_);
  for (uint32_t source = 0; source < (uint32_t)kDeviceCount; ++source) {
    for (uint32_t target = 0; target < (uint32_t)kDeviceCount; ++target) {
      if (source == target) {
        continue;
      }
      const auto edge = iree_hal_topology_query_edge(topology, source, target);
      const uint32_t capabilities =
          iree_hal_topology_edge_capability_flags(edge.lo);
      const uint32_t link_class = iree_hal_topology_edge_link_class(edge.lo);
      const std::string suffix =
          std::to_string(source) + std::to_string(target);
      RecordProperty("edge_capability_flags_" + suffix,
                     std::to_string(capabilities));
      RecordProperty("edge_link_class_" + suffix, std::to_string(link_class));
      EXPECT_EQ(capabilities, (uint32_t)IREE_HAL_TOPOLOGY_CAPABILITY_NONE)
          << "edge " << source << "->" << target;
      EXPECT_EQ(link_class, (uint32_t)IREE_HAL_TOPOLOGY_LINK_CLASS_HOST_STAGED)
          << "edge " << source << "->" << target;
    }
  }
  for (int i = 0; i < kDeviceCount; ++i) {
    const auto* info = iree_hal_device_topology_info(devices_[i]);
    ASSERT_NE(info, nullptr);
    EXPECT_EQ(info->can_p2p_with, 0u) << "device " << i;
  }

  // Same scope, same copy, succeeding over that bare edge.
  Ref<iree_hal_pool_t> first_pool;
  Ref<iree_hal_pool_t> second_pool;
  IREE_ASSERT_OK(
      CreatePool(0, kDeviceCount, RequiredPlacementFor(0), &first_pool));
  IREE_ASSERT_OK(
      CreatePool(0, kDeviceCount, RequiredPlacementFor(1), &second_pool));
  Ref<iree_hal_buffer_t> first;
  Ref<iree_hal_buffer_t> second;
  ASSERT_NO_FATAL_FAILURE(Allocate(first_pool, &first));
  ASSERT_NO_FATAL_FAILURE(Allocate(second_pool, &second));
  IREE_ASSERT_OK(Fill(0, first, 0x0F1E2D3Cu));
  IREE_ASSERT_OK(Fill(1, second, 0x00000000u));
  IREE_ASSERT_OK(Copy(0, first, second));
  EXPECT_EQ(Download(1, second),
            std::vector<uint32_t>(kWordCount, 0x0F1E2D3Cu));
}

//===----------------------------------------------------------------------===//
// Where a cross-device allocation lives
//===----------------------------------------------------------------------===//

// A cross-device scope does not relocate storage into shared host memory: each
// REQUIRED placement is honored on its own card, in real device-local memory,
// and the two allocations are physically distinct.
TEST_F(PeerDeviceTest, PoolPlacementIsPerPhysicalDevice) {
  std::array<iree_hal_physical_memory_id_t, kDeviceCount> backing_ids = {};
  for (int placed_on = 0; placed_on < kDeviceCount; ++placed_on) {
    const auto placement = RequiredPlacementFor(placed_on);
    ASSERT_NE(placement.node, IREE_HAL_TOPOLOGY_NODE_ORDINAL_INVALID);
    Ref<iree_hal_pool_t> pool;
    IREE_ASSERT_OK(CreatePool(0, kDeviceCount, placement, &pool));

    iree_hal_pool_capabilities_t capabilities = {};
    iree_hal_pool_query_capabilities(pool, &capabilities);
    RecordProperty("memory_type_" + std::to_string(placed_on),
                   std::to_string((uint32_t)capabilities.memory_type));
    RecordProperty("supported_usage_" + std::to_string(placed_on),
                   std::to_string((uint32_t)capabilities.supported_usage));

    // A REQUIRED placement that silently moved would make the whole
    // cross-device story unfalsifiable, so the achieved node is asserted.
    EXPECT_EQ(capabilities.placement.mode, IREE_HAL_POOL_PLACEMENT_REQUIRED);
    EXPECT_EQ(capabilities.placement.node, placement.node);

    // Real VRAM, not a host aperture: device-local, not host-visible, and
    // transfer-only because it cannot be mapped.
    EXPECT_TRUE(iree_all_bits_set(capabilities.memory_type,
                                  IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL));
    EXPECT_FALSE(iree_any_bit_set(capabilities.memory_type,
                                  IREE_HAL_MEMORY_TYPE_HOST_VISIBLE));
    EXPECT_TRUE(iree_all_bits_set(capabilities.supported_usage,
                                  IREE_HAL_BUFFER_USAGE_TRANSFER));
    EXPECT_FALSE(iree_any_bit_set(capabilities.supported_usage,
                                  IREE_HAL_BUFFER_USAGE_MAPPING));

    Ref<iree_hal_buffer_t> buffer;
    ASSERT_NO_FATAL_FAILURE(Allocate(pool, &buffer));

    // Both participating devices can address the one allocation. Whether the
    // two addresses coincide is a backend choice and is not asserted.
    for (int viewer = 0; viewer < kDeviceCount; ++viewer) {
      const iree_hal_memory_site_t site = {IREE_HAL_MEMORY_SITE_QUEUE,
                                           families_[viewer]};
      iree_hal_memory_scope_t scope = {};
      IREE_ASSERT_OK(
          iree_hal_device_group_resolve_memory_scope(group_, site, &scope));
      iree_hal_buffer_native_binding_slot_t slot = {};
      IREE_ASSERT_OK(iree_hal_pool_resolve_binding(
          pool, scope, IREE_HAL_BUFFER_INTERFACE_DEVICE_ADDRESS, &slot));
      const auto binding = iree_hal_buffer_native_binding(buffer, slot);
      EXPECT_NE(binding.device_address, 0u)
          << "buffer placed on card " << placed_on << " seen by device "
          << viewer;
    }

    const auto view = iree_hal_buffer_memory_view(buffer);
    ASSERT_NE(view.backing, nullptr);
    backing_ids[placed_on] = view.backing->physical_backing_id;
    EXPECT_GE(view.backing->native_allocation.byte_length, kPayloadSize);
  }

  // Equal nonzero identities would mean one shared allocation behind both
  // placements; distinct nonzero identities prove two native allocations.
  for (int i = 0; i < kDeviceCount; ++i) {
    ASSERT_FALSE(backing_ids[i].words[0] == 0 && backing_ids[i].words[1] == 0)
        << "card " << i << " reports no physical identity";
  }
  EXPECT_FALSE(backing_ids[0].words[0] == backing_ids[1].words[0] &&
               backing_ids[0].words[1] == backing_ids[1].words[1]);
}

// A scope naming both cards does not pool their capacity: one allocation still
// comes from one card's memory. Capacities are SKU specific, so only the
// relationship between the three scopes is asserted.
TEST_F(PeerDeviceTest, TwoCardScopeDoesNotAggregateCapacity) {
  const iree_hal_pool_placement_t automatic = {
      IREE_HAL_POOL_PLACEMENT_AUTOMATIC, 0};
  std::array<uint64_t, kDeviceCount> single = {};
  for (int i = 0; i < kDeviceCount; ++i) {
    Ref<iree_hal_pool_t> pool;
    IREE_ASSERT_OK(CreatePool(i, 1, automatic, &pool));
    iree_hal_pool_capabilities_t capabilities = {};
    iree_hal_pool_query_capabilities(pool, &capabilities);
    single[i] = capabilities.physical_capacity;
    EXPECT_GT(single[i], 0u) << "card " << i;
    RecordProperty("single_capacity_" + std::to_string(i),
                   std::to_string(single[i]));
  }

  Ref<iree_hal_pool_t> both;
  IREE_ASSERT_OK(CreatePool(0, kDeviceCount, automatic, &both));
  iree_hal_pool_capabilities_t capabilities = {};
  iree_hal_pool_query_capabilities(both, &capabilities);
  RecordProperty("both_capacity",
                 std::to_string(capabilities.physical_capacity));
  RecordProperty("both_placement_mode",
                 std::to_string((uint32_t)capabilities.placement.mode));
  RecordProperty("both_placement_node",
                 std::to_string((uint32_t)capabilities.placement.node));

  EXPECT_GT(capabilities.physical_capacity, 0u);
  EXPECT_LT(capabilities.physical_capacity, single[0] + single[1])
      << "a two-card scope must not advertise aggregated capacity";
  EXPECT_EQ(capabilities.physical_capacity, single[0]);
}

// Virtual buffers and advertised virtual-memory classes agree. Neither the
// class count nor the absence of support is the contract; their agreement is,
// because a reservation that cannot be backed must not appear to succeed.
TEST_F(PeerDeviceTest, VirtualBufferSupportMatchesAdvertisedClasses) {
  bool every_device_supports = true;
  for (int i = 0; i < kDeviceCount; ++i) {
    const auto* virtual_memory =
        iree_hal_device_spec_virtual_memory(iree_hal_device_spec(devices_[i]));
    const iree_host_size_t class_count =
        virtual_memory ? virtual_memory->class_count : 0;
    RecordProperty("virtual_memory_class_count_" + std::to_string(i),
                   std::to_string(class_count));
    every_device_supports &= class_count > 0;
  }

  const iree_hal_pool_placement_t automatic = {
      IREE_HAL_POOL_PLACEMENT_AUTOMATIC, 0};
  std::array<Ref<iree_hal_pool_t>, kDeviceCount> pools;
  iree_hal_pool_t* sources[kDeviceCount] = {};
  for (int i = 0; i < kDeviceCount; ++i) {
    IREE_ASSERT_OK(CreatePool(i, 1, automatic, &pools[i]));
    sources[i] = pools[i].get();
  }
  iree_hal_pool_family_access_t families[kDeviceCount] = {};
  for (int i = 0; i < kDeviceCount; ++i) {
    families[i].family = families_[i];
    families[i].usage = IREE_HAL_BUFFER_USAGE_TRANSFER;
  }
  const iree_hal_pool_scope_t scope = {
      .family_count = (iree_host_size_t)kDeviceCount,
      .families = families,
  };
  const iree_hal_virtual_buffer_sources_t declared = {
      .pool_count = (iree_host_size_t)kDeviceCount,
      .pools = sources,
  };

  // Unsupported combinations report zeroed capabilities rather than failing.
  iree_hal_virtual_buffer_capabilities_t capabilities = {};
  IREE_ASSERT_OK(iree_hal_virtual_buffer_query_capabilities(
      group_, scope, declared, iree_allocator_system(), &capabilities));
  RecordProperty("virtual_buffer_max_byte_length",
                 std::to_string(capabilities.max_byte_length));
  EXPECT_EQ(capabilities.max_byte_length != 0, every_device_supports);

  if (capabilities.max_byte_length) {
    return;
  }
  // No advertised geometry must mean no reservation, not a silent one.
  iree_hal_virtual_buffer_options_t options = {};
  options.byte_length = kPayloadSize;
  Ref<iree_hal_buffer_t> buffer;
  const iree::Status refused(
      iree_hal_virtual_buffer_create(group_, scope, declared, &options,
                                     iree_allocator_system(), buffer.out()));
  EXPECT_FALSE(refused.ok()) << "virtual buffer created without any "
                                "advertised virtual memory class";
  EXPECT_EQ(buffer.get(), nullptr);
}

}  // namespace
}  // namespace iree::hal::amd::cts
