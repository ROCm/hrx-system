// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/fabric/fabric.h"

#include <atomic>
#include <barrier>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "iree/base/threading/affinity.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

// Captures the selected service before native creation. Rejecting construction
// also verifies that a failed preferred service is not retried on another node.
class AmdFabricProactorTest : public ::testing::Test {
 protected:
  void CheckSelection(const std::vector<uint32_t>& nodes,
                      iree_hal_amd_fabric_proactor_placement_t placement,
                      uint32_t requested_node, uint32_t selected_node,
                      iree::StatusCode expected_status_code,
                      uint32_t creation_count,
                      const char* expected_diagnostic) {
    iree_thread_affinity_set_t processors = {};
    iree_bitmap_set(iree_thread_affinity_set_bitmap(&processors), 7);
    auto options = iree_async_proactor_pool_options_default();
    options.proactor_options.worker_processor_set = &processors;
    options.proactor_create = CaptureCreation;
    options.runner = {};
    iree_async_proactor_pool_t* pool = nullptr;
    IREE_ASSERT_OK(iree_async_proactor_pool_create(
        nodes.size(), nodes.data(), options, iree_allocator_system(), &pool));
    creation_count_ = 0;
    selected_node_ = UINT32_MAX;
    iree_async_proactor_pool_entry_t* entry = nullptr;
    const amdf_endpoint_id_t endpoint_id = {{0x1234, 0x5678}};
    iree::Status status(iree_hal_amd_fabric_acquire_proactor(
        pool, &endpoint_id, IREE_SV("test-endpoint"), placement, requested_node,
        &entry));
    EXPECT_EQ(status.code(), expected_status_code);
    const std::string diagnostic = status.ToString();
    if (creation_count) {
      EXPECT_THAT(diagnostic, testing::HasSubstr("native creation rejected"));
    } else {
      EXPECT_THAT(
          diagnostic,
          testing::HasSubstr("proactor pool has no entry for NUMA node 9"));
    }
    EXPECT_THAT(diagnostic,
                testing::HasSubstr("AMD endpoint 'test-endpoint' "
                                   "(00000000000012340000000000005678)"));
    EXPECT_THAT(diagnostic, testing::HasSubstr(expected_diagnostic));
    EXPECT_EQ(entry, nullptr);
    EXPECT_EQ(creation_count_, creation_count);
    EXPECT_EQ(selected_node_, selected_node);
    iree_async_proactor_pool_release(pool);
  }

 private:
  static iree_status_t CaptureCreation(iree_async_proactor_options_t options,
                                       iree_allocator_t allocator,
                                       iree_async_proactor_t** out_proactor) {
    ++creation_count_;
    selected_node_ = options.worker_affinity.group_any
                         ? options.worker_affinity.group
                         : UINT32_MAX;
    EXPECT_EQ(options.threading_mode,
              IREE_ASYNC_PROACTOR_THREADING_CROSS_THREAD);
    EXPECT_NE(options.worker_processor_set, nullptr);
    if (options.worker_processor_set) {
      EXPECT_TRUE(
          iree_thread_affinity_set_test(options.worker_processor_set, 7));
    }
    *out_proactor = nullptr;
    return iree_make_status(IREE_STATUS_ABORTED, "native creation rejected");
  }

  // Construction attempts in the current dependency-mocked acquisition.
  static thread_local uint32_t creation_count_;
  // Affinity passed to the selected native proactor creator.
  static thread_local uint32_t selected_node_;
};
thread_local uint32_t AmdFabricProactorTest::creation_count_ = 0;
thread_local uint32_t AmdFabricProactorTest::selected_node_ = UINT32_MAX;

TEST_F(AmdFabricProactorTest, PrefersMatchingNativeNode) {
  CheckSelection(
      {UINT32_MAX, 17, 3},
      IREE_HAL_AMD_FABRIC_PROACTOR_PLACEMENT_ENDPOINT_LOCALITY, 3, 3,
      iree::StatusCode::kAborted, 1,
      "endpoint-reported NUMA node 3 selected matching caller service");
}

TEST_F(AmdFabricProactorTest, UnreportedLocalityUsesCallerDefault) {
  CheckSelection(
      {17, 3}, IREE_HAL_AMD_FABRIC_PROACTOR_PLACEMENT_ENDPOINT_LOCALITY,
      UINT32_MAX, 17, iree::StatusCode::kAborted, 1,
      "endpoint reports no host NUMA locality; selected caller default service "
      "on NUMA node 17");
}

TEST_F(AmdFabricProactorTest, UnavailableLocalityUsesCallerDefault) {
  CheckSelection(
      {17, 3}, IREE_HAL_AMD_FABRIC_PROACTOR_PLACEMENT_ENDPOINT_LOCALITY, 9, 17,
      iree::StatusCode::kAborted, 1,
      "endpoint-reported NUMA node 9 is absent from caller service pool; "
      "selected caller default service on NUMA node 17");
}

TEST_F(AmdFabricProactorTest, PreservesUnpinnedCallerService) {
  CheckSelection(
      {UINT32_MAX}, IREE_HAL_AMD_FABRIC_PROACTOR_PLACEMENT_ENDPOINT_LOCALITY, 3,
      UINT32_MAX, iree::StatusCode::kAborted, 1,
      "endpoint-reported NUMA node 3 is absent from caller service pool; "
      "caller default service has unspecified NUMA placement");
}

TEST_F(AmdFabricProactorTest, ExplicitPlacementSelectsExactNode) {
  CheckSelection({17, 3}, IREE_HAL_AMD_FABRIC_PROACTOR_PLACEMENT_EXPLICIT_NODE,
                 3, 3, iree::StatusCode::kAborted, 1,
                 "explicit host placement requested NUMA node 3");
}

TEST_F(AmdFabricProactorTest, ExplicitPlacementRejectsMissingNode) {
  CheckSelection({17, 3}, IREE_HAL_AMD_FABRIC_PROACTOR_PLACEMENT_EXPLICIT_NODE,
                 9, UINT32_MAX, iree::StatusCode::kNotFound, 0,
                 "explicit host placement requested NUMA node 9");
}

struct NativeInstance {
  // Distinct instance-owned storage used as the native system scope identity.
  int system_scope = 0;
  // Native policy captured at the public construction boundary.
  amdf_native_lifetime_t native_lifetime = AMDF_NATIVE_LIFETIME_PROCESS;
  // Number of instances destroyed by the dependency mock.
  static std::atomic<int> destroy_count;
};
std::atomic<int> NativeInstance::destroy_count = 0;

amdf_status_t AMDF_CALL CreateInstance(const amdf_instance_create_info_t* info,
                                       amdf_instance_t** out_instance) {
  auto* instance = new NativeInstance;
  instance->native_lifetime = info->native_lifetime;
  *out_instance = reinterpret_cast<amdf_instance_t*>(instance);
  return AMDF_STATUS_OK;
}

amdf_status_t AMDF_CALL DestroyInstance(amdf_instance_t* instance) {
  delete reinterpret_cast<NativeInstance*>(instance);
  ++NativeInstance::destroy_count;
  return AMDF_STATUS_OK;
}

amdf_status_t AMDF_CALL EnumerateScopes(amdf_instance_t* instance,
                                        uint32_t capacity,
                                        amdf_memory_scope_t** scopes,
                                        uint32_t* out_count) {
  *out_count = 1;
  if (!capacity) {
    return amdf_make_api_status(AMDF_STATUS_CODE_BUFFER_TOO_SMALL);
  }
  scopes[0] = reinterpret_cast<amdf_memory_scope_t*>(
      &reinterpret_cast<NativeInstance*>(instance)->system_scope);
  return AMDF_STATUS_OK;
}

amdf_status_t AMDF_CALL QueryScope(amdf_memory_scope_t* scope,
                                   amdf_memory_scope_info_t* out_info) {
  out_info->kind = AMDF_MEMORY_SCOPE_KIND_SYSTEM;
  return AMDF_STATUS_OK;
}

amdf_status_t AMDF_CALL EnumerateEndpoints(amdf_instance_t* instance,
                                           uint32_t capacity,
                                           amdf_endpoint_summary_t* summaries,
                                           uint32_t* out_count) {
  *out_count = 3;
  if (!capacity) {
    return AMDF_STATUS_OK;
  }
  if (capacity < 3) {
    return amdf_make_api_status(AMDF_STATUS_CODE_BUFFER_TOO_SMALL);
  }
  for (uint32_t i = 0; i < 3; ++i) {
    summaries[i] = {};
    summaries[i].id.words[0] = i + 1;
    summaries[i].engine_kind =
        i == 1 ? AMDF_ENGINE_KIND_XDNA : AMDF_ENGINE_KIND_GPU;
    std::strcpy(summaries[i].name, i == 1 ? "NPU" : "GPU");
  }
  return AMDF_STATUS_OK;
}

amdf_api_t NativeApi() {
  amdf_api_t api = {
      .instance_create = CreateInstance,
      .instance_destroy = DestroyInstance,
      .endpoint_enumerate = EnumerateEndpoints,
      .instance_enumerate_memory_scopes = EnumerateScopes,
      .memory_scope_query_info = QueryScope,
  };
  // No engine extension or device creation callbacks exist in passive
  // discovery.
  return api;
}

TEST(AmdFabricTest, PreservesAllEngineIdentitiesWithoutActivation) {
  auto api = NativeApi();
  iree_hal_amd_fabric_t* fabric = nullptr;
  const int before = NativeInstance::destroy_count;
  IREE_ASSERT_OK(iree_hal_amd_fabric_create(&api, AMDF_NATIVE_LIFETIME_PROCESS,
                                            iree_allocator_system(), &fabric));
  EXPECT_EQ(fabric->api, &api);
  EXPECT_NE(fabric->system_scope, nullptr);
  ASSERT_EQ(fabric->endpoint_count, 3u);
  EXPECT_EQ(fabric->endpoints[0].engine_kind, AMDF_ENGINE_KIND_GPU);
  EXPECT_EQ(fabric->endpoints[1].engine_kind, AMDF_ENGINE_KIND_XDNA);
  EXPECT_EQ(fabric->endpoints[2].engine_kind, AMDF_ENGINE_KIND_GPU);
  EXPECT_EQ(fabric->endpoints[2].id.words[0], 3u);
  iree_hal_amd_fabric_retain(fabric);
  iree_hal_amd_fabric_release(fabric);
  EXPECT_EQ(NativeInstance::destroy_count, before);
  EXPECT_EQ(fabric->endpoints[1].id.words[0], 2u);
  iree_hal_amd_fabric_release(fabric);
  EXPECT_EQ(NativeInstance::destroy_count, before + 1);
}

TEST(AmdFabricTest, ExplicitCreationIsolatesNativeInstancesAndScopes) {
  auto api = NativeApi();
  iree_hal_amd_fabric_t *first = nullptr, *second = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_fabric_create(&api, AMDF_NATIVE_LIFETIME_PROCESS,
                                            iree_allocator_system(), &first));
  IREE_ASSERT_OK(iree_hal_amd_fabric_create(&api, AMDF_NATIVE_LIFETIME_PROCESS,
                                            iree_allocator_system(), &second));
  EXPECT_NE(first->instance, second->instance);
  EXPECT_NE(first->system_scope, second->system_scope);
  iree_hal_amd_fabric_release(first);
  EXPECT_EQ(second->endpoint_count, 3u);
  iree_hal_amd_fabric_release(second);
}

TEST(AmdFabricTest, ForwardsExplicitNativeLifetimePolicy) {
  auto api = NativeApi();
  for (amdf_native_lifetime_t lifetime :
       {AMDF_NATIVE_LIFETIME_PROCESS, AMDF_NATIVE_LIFETIME_INSTANCE}) {
    iree_hal_amd_fabric_t* fabric = nullptr;
    IREE_ASSERT_OK(iree_hal_amd_fabric_create(
        &api, lifetime, iree_allocator_system(), &fabric));
    EXPECT_EQ(
        reinterpret_cast<NativeInstance*>(fabric->instance)->native_lifetime,
        lifetime);
    iree_hal_amd_fabric_release(fabric);
  }
}

TEST(AmdFabricTest, EmptyDiscoveryRetainsTheNativeInstance) {
  auto api = NativeApi();
  api.endpoint_enumerate = +[](amdf_instance_t*, uint32_t,
                               amdf_endpoint_summary_t*, uint32_t* count) {
    *count = 0;
    return AMDF_STATUS_OK;
  };
  iree_hal_amd_fabric_t* fabric = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_fabric_create(&api, AMDF_NATIVE_LIFETIME_PROCESS,
                                            iree_allocator_system(), &fabric));
  EXPECT_EQ(fabric->endpoint_count, 0u);
  EXPECT_EQ(fabric->endpoints, nullptr);
  EXPECT_NE(fabric->system_scope, nullptr);
  iree_hal_amd_fabric_release(fabric);
}

TEST(AmdFabricTest, LogicalContextsShareOnlyTheirEndpointAndNodeQueue) {
  auto api = NativeApi();
  iree_hal_amd_fabric_t* fabric = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_fabric_create(&api, AMDF_NATIVE_LIFETIME_PROCESS,
                                            iree_allocator_system(), &fabric));
  iree_hal_amd_fabric_allocation_queue_t* first = nullptr;
  iree_hal_amd_fabric_allocation_queue_t* second = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_fabric_acquire_allocation_queue(
      fabric, &fabric->endpoints[0].id, UINT32_MAX, &first));
  IREE_ASSERT_OK(iree_hal_amd_fabric_acquire_allocation_queue(
      fabric, &fabric->endpoints[0].id, UINT32_MAX, &second));
  EXPECT_EQ(first, second);
  iree_hal_amd_fabric_allocation_queue_t* peer = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_fabric_acquire_allocation_queue(
      fabric, &fabric->endpoints[2].id, UINT32_MAX, &peer));
  EXPECT_NE(first, peer);
  iree_hal_amd_fabric_allocation_queue_t* local = nullptr;
  IREE_ASSERT_OK(iree_hal_amd_fabric_acquire_allocation_queue(
      fabric, &fabric->endpoints[0].id, 0, &local));
  EXPECT_NE(first, local);
  iree_hal_amd_fabric_release_allocation_queue(fabric, peer);
  iree_hal_amd_fabric_release_allocation_queue(fabric, local);
  iree_hal_amd_fabric_release_allocation_queue(fabric, first);
  // Independent provider/request references remain valid after the last device
  // acquisition retires the cache entry and releases its native owner.
  iree_hal_amd_fabric_allocation_queue_retain(second);
  iree_hal_amd_fabric_release_allocation_queue(fabric, second);
  iree_hal_amd_fabric_release(fabric);
  iree_hal_amd_fabric_allocation_queue_release(second);
}

class AmdFabricAllocationLifetimeTest : public ::testing::Test {
 protected:
  void SetUp() override {
    api_ = NativeApi();
    IREE_ASSERT_OK(iree_hal_amd_fabric_create(
        &api_, AMDF_NATIVE_LIFETIME_PROCESS, {this, Control}, &fabric_));
    dormant_allocations_ = live_allocations_.load();
  }

  void TearDown() override {
    iree_hal_amd_fabric_release(fabric_);
    EXPECT_EQ(live_allocations_.load(), 0u);
  }

  static iree_status_t Control(void* user_data,
                               iree_allocator_command_t command,
                               const void* params, void** inout_pointer) {
    auto* self = static_cast<AmdFabricAllocationLifetimeTest*>(user_data);
    const bool had_pointer = *inout_pointer != nullptr;
    const auto system = iree_allocator_system();
    iree_status_t status =
        system.ctl(system.self, command, params, inout_pointer);
    if (iree_status_is_ok(status)) {
      if (command == IREE_ALLOCATOR_COMMAND_FREE && had_pointer) {
        --self->live_allocations_;
      } else if (command != IREE_ALLOCATOR_COMMAND_FREE && !had_pointer) {
        ++self->live_allocations_;
      }
    }
    return status;
  }

  // Native dependency stays live through all device generations.
  amdf_api_t api_ = {};
  // Shared native owner retained while its allocation consumers come and go.
  iree_hal_amd_fabric_t* fabric_ = nullptr;
  // Outstanding host allocations, including the real worker and thread handle.
  std::atomic<size_t> live_allocations_{0};
  // Discovery's allocation footprint before any device acquires a worker.
  size_t dormant_allocations_ = 0;
};

TEST_F(AmdFabricAllocationLifetimeTest, LastConsumerRetiresWorkerBeforeFabric) {
  for (int generation = 0; generation < 3; ++generation) {
    iree_hal_amd_fabric_allocation_queue_t* first = nullptr;
    iree_hal_amd_fabric_allocation_queue_t* second = nullptr;
    IREE_ASSERT_OK(iree_hal_amd_fabric_acquire_allocation_queue(
        fabric_, &fabric_->endpoints[0].id, UINT32_MAX, &first));
    IREE_ASSERT_OK(iree_hal_amd_fabric_acquire_allocation_queue(
        fabric_, &fabric_->endpoints[0].id, UINT32_MAX, &second));
    EXPECT_EQ(first, second);
    iree_hal_amd_fabric_release_allocation_queue(fabric_, first);
    EXPECT_GT(live_allocations_.load(), dormant_allocations_);
    iree_hal_amd_fabric_release_allocation_queue(fabric_, second);
    EXPECT_EQ(live_allocations_.load(), dormant_allocations_);
  }
}

TEST_F(AmdFabricAllocationLifetimeTest,
       ConcurrentConsumersShareAndRetireWorker) {
  constexpr size_t kConsumerCount = 4;
  std::barrier<> acquired(kConsumerCount);
  std::barrier<> released(kConsumerCount);
  std::vector<std::thread> consumers;
  iree_hal_amd_fabric_allocation_queue_t* queues[kConsumerCount] = {};
  for (size_t i = 0; i < kConsumerCount; ++i) {
    consumers.emplace_back([&, i] {
      for (int generation = 0; generation < 4; ++generation) {
        IREE_EXPECT_OK(iree_hal_amd_fabric_acquire_allocation_queue(
            fabric_, &fabric_->endpoints[0].id, UINT32_MAX, &queues[i]));
        acquired.arrive_and_wait();
        EXPECT_EQ(queues[i], queues[0]);
        iree_hal_amd_fabric_release_allocation_queue(fabric_, queues[i]);
        released.arrive_and_wait();
        EXPECT_EQ(live_allocations_.load(), dormant_allocations_);
        released.arrive_and_wait();
      }
    });
  }
  for (auto& consumer : consumers) {
    consumer.join();
  }
}

amdf_status_t AMDF_CALL FailEnumeration(amdf_instance_t* instance,
                                        uint32_t capacity,
                                        amdf_endpoint_summary_t* summaries,
                                        uint32_t* out_count) {
  return amdf_make_api_status(AMDF_STATUS_CODE_PERMISSION_DENIED);
}

TEST(AmdFabricTest, FailedDiscoveryReleasesTheUnpublishedOwner) {
  auto api = NativeApi();
  api.endpoint_enumerate = FailEnumeration;
  iree_hal_amd_fabric_t* fabric = nullptr;
  const int before = NativeInstance::destroy_count;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_PERMISSION_DENIED,
      iree_hal_amd_fabric_create(&api, AMDF_NATIVE_LIFETIME_PROCESS,
                                 iree_allocator_system(), &fabric));
  EXPECT_EQ(fabric, nullptr);
  EXPECT_EQ(NativeInstance::destroy_count, before + 1);
}

struct NativeEndpoint {
  // Native PCI device identifiers, independent of attachment availability.
  amdf_pci_info_t pci = {};
  // Cached optional attachment address supplied by the native dependency.
  amdf_endpoint_pci_address_t address = {};
  // Status returned by the native dependency before publishing outputs.
  amdf_status_t status = AMDF_STATUS_OK;
};

amdf_status_t AMDF_CALL QueryEndpoint(amdf_endpoint_t* endpoint,
                                      amdf_endpoint_info_t* out_info) {
  const auto* native = reinterpret_cast<NativeEndpoint*>(endpoint);
  EXPECT_EQ(out_info->type, AMDF_STRUCTURE_TYPE_ENDPOINT_INFO);
  EXPECT_EQ(out_info->structure_size, sizeof(*out_info));
  auto* address = static_cast<amdf_endpoint_pci_address_t*>(out_info->next);
  EXPECT_EQ(address->type, AMDF_STRUCTURE_TYPE_ENDPOINT_PCI_ADDRESS);
  EXPECT_EQ(address->structure_size, sizeof(*address));
  EXPECT_EQ(address->next, nullptr);
  if (!amdf_status_is_ok(native->status)) {
    return native->status;
  }
  out_info->pci = native->pci;
  address->available = native->address.available;
  address->domain = native->address.domain;
  address->bus = native->address.bus;
  address->device = native->address.device;
  address->function = native->address.function;
  return AMDF_STATUS_OK;
}

TEST(AmdFabricTest, PreservesPciIdentityAndOptionalAddressAvailability) {
  const amdf_api_t api = {.endpoint_query_info = QueryEndpoint};
  const iree_string_view_t name = IREE_SV("physical AMD endpoint");
  for (const auto& address : {
           amdf_endpoint_pci_address_t{},
           amdf_endpoint_pci_address_t{.available = 1},
           amdf_endpoint_pci_address_t{
               .available = 1,
               .domain = 0x1234,
               .bus = 0xab,
               .device = 0x1f,
               .function = 7,
           },
       }) {
    NativeEndpoint endpoint = {
        .pci =
            {
                .vendor_id = 0x1002,
                .device_id = 0x744c,
                .revision_id = 0xc8,
            },
        .address = address,
    };
    iree_hal_physical_device_identity_t identity = {};
    IREE_ASSERT_OK(iree_hal_amd_fabric_query_physical_device_identity(
        &api, reinterpret_cast<amdf_endpoint_t*>(&endpoint), name, &identity));
    EXPECT_EQ(identity.display_name.data, name.data);
    EXPECT_EQ(identity.display_name.size, name.size);
    EXPECT_EQ(identity.vendor_id, endpoint.pci.vendor_id);
    EXPECT_EQ(identity.device_id, endpoint.pci.device_id);
    EXPECT_EQ(identity.revision_id, endpoint.pci.revision_id);
    EXPECT_EQ(identity.flags,
              address.available
                  ? IREE_HAL_PHYSICAL_DEVICE_IDENTITY_FLAG_PCI_ADDRESS
                  : IREE_HAL_PHYSICAL_DEVICE_IDENTITY_FLAG_NONE);
    EXPECT_EQ(identity.pci.domain, address.domain);
    EXPECT_EQ(identity.pci.bus, address.bus);
    EXPECT_EQ(identity.pci.device, address.device);
    EXPECT_EQ(identity.pci.function, address.function);
  }
}

TEST(AmdFabricTest, FailedIdentityQueryPreservesCallerOutput) {
  const amdf_api_t api = {.endpoint_query_info = QueryEndpoint};
  NativeEndpoint endpoint = {
      .status = amdf_make_api_status(AMDF_STATUS_CODE_PERMISSION_DENIED),
  };
  iree_hal_physical_device_identity_t identity = {
      .display_name = IREE_SV("unchanged"),
      .vendor_id = 42,
  };
  const auto expected = identity;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_PERMISSION_DENIED,
                        iree_hal_amd_fabric_query_physical_device_identity(
                            &api, reinterpret_cast<amdf_endpoint_t*>(&endpoint),
                            IREE_SV("unpublished"), &identity));
  EXPECT_EQ(std::memcmp(&identity, &expected, sizeof(identity)), 0);
}

}  // namespace
