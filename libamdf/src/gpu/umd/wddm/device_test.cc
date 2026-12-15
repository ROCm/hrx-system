// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/gpu/umd/device.h"

#include <malloc.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include "gtest/gtest.h"
#include "libamdf/src/allocator.h"
#include "libamdf/src/gpu/umd/wddm/memory_profile.h"
#include "libamdf/src/gpu/umd/wddm/provider/fake_api.h"
#include "libamdf/src/platform/windows/endpoint.h"

namespace {

constexpr NTSTATUS kSuccess = 0;
constexpr NTSTATUS kFailure = static_cast<NTSTATUS>(0xC0000001u);

enum class Operation {
  kQueryMemoryCapabilities,
  kQueryStoreCapabilities,
  kCreateDevice,
  kCreatePagingQueue,
  kQueryLocalCapacity,
  kDestroyPagingQueue,
  kDestroyDevice,
  kCloseAdapter,
};

struct FakeKmtState {
  // Page-fault result for explicitly requested diagnostic calls.
  const D3DKMT_DEVICEPAGEFAULT_STATE* fault = nullptr;
  // Status returned after populating the native output.
  NTSTATUS fault_status = kSuccess;
  // Native result returned by physical-local capacity admission.
  NTSTATUS local_capacity_status = kSuccess;
  // Native result returned by the GPU memory-capability query.
  NTSTATUS memory_capabilities_status = kSuccess;
  // Native result returned by the CPU-visible atomic-update-width query.
  NTSTATUS store_capabilities_status = kSuccess;
  // Whether the adapter reports atomic 64-bit updates visible to the CPU.
  bool atomic_update_64 = true;
  // Number of paging-queue releases rejected before native consumption.
  uint32_t paging_queue_destroy_failures_remaining = 1;
  // Sync-object handle returned with the paging queue, or zero for malformed
  // output.
  D3DKMT_HANDLE paging_sync_object = 0;
  // Ordered native KMT operations used to verify local and published ownership.
  std::vector<Operation> operations;
  // Host allocations still owned by endpoint/device bookkeeping.
  uint32_t live_allocation_count = 0;
  // Number of successfully released paging queues.
  uint32_t paging_queue_destroy_success_count = 0;
  // Number of successfully released logical devices.
  uint32_t device_destroy_success_count = 0;
  // Number of successfully closed endpoint adapters.
  uint32_t adapter_close_success_count = 0;
  // Mapped paging progress returned with the malformed queue result.
  volatile uint64_t paging_progress = 0;
};

FakeKmtState* current_state = nullptr;

void* AMDF_CALL Allocate(void* user_data, uint64_t byte_length,
                         uint64_t minimum_alignment) {
  auto* state = static_cast<FakeKmtState*>(user_data);
  void* pointer = _aligned_malloc(static_cast<size_t>(byte_length),
                                  static_cast<size_t>(minimum_alignment));
  if (pointer != nullptr) {
    ++state->live_allocation_count;
  }
  return pointer;
}

void AMDF_CALL Free(void* user_data, void* allocation) {
  if (allocation == nullptr) {
    return;
  }
  auto* state = static_cast<FakeKmtState*>(user_data);
  EXPECT_NE(state->live_allocation_count, 0u);
  --state->live_allocation_count;
  _aligned_free(allocation);
}

NTSTATUS APIENTRY FakeQueryAdapterInfo(const D3DKMT_QUERYADAPTERINFO* query) {
  EXPECT_EQ(query->hAdapter, 0x08u);
  if (query->Type == KMTQAITYPE_GETSEGMENTGROUPSIZE) {
    current_state->operations.push_back(Operation::kQueryLocalCapacity);
    EXPECT_EQ(query->PrivateDriverDataSize,
              sizeof(D3DKMT_SEGMENTGROUPSIZEINFO));
    auto* sizes =
        static_cast<D3DKMT_SEGMENTGROUPSIZEINFO*>(query->pPrivateDriverData);
    EXPECT_EQ(sizes->PhysicalAdapterIndex, 0u);
    sizes->LocalMemory = UINT64_C(8) << 30;
    return current_state->local_capacity_status;
  }
  if (query->Type == KMTQAITYPE_WDDM_2_0_CAPS) {
    current_state->operations.push_back(Operation::kQueryStoreCapabilities);
    EXPECT_EQ(query->PrivateDriverDataSize, sizeof(D3DKMT_WDDM_2_0_CAPS));
    auto* scheduling =
        static_cast<D3DKMT_WDDM_2_0_CAPS*>(query->pPrivateDriverData);
    scheduling->Support64BitAtomics = current_state->atomic_update_64;
    return current_state->store_capabilities_status;
  }
  current_state->operations.push_back(Operation::kQueryMemoryCapabilities);
  EXPECT_EQ(query->Type, KMTQAITYPE_QUERY_GPUMMU_CAPS);
  EXPECT_EQ(query->PrivateDriverDataSize, sizeof(D3DKMT_QUERY_GPUMMU_CAPS));
  if (current_state->memory_capabilities_status != kSuccess) {
    return current_state->memory_capabilities_status;
  }
  auto* gpu_mmu =
      static_cast<D3DKMT_QUERY_GPUMMU_CAPS*>(query->pPrivateDriverData);
  EXPECT_EQ(gpu_mmu->PhysicalAdapterIndex, 0u);
  gpu_mmu->Caps.Flags.ReadOnlyMemorySupported = 1;
  gpu_mmu->Caps.Flags.NoExecuteMemorySupported = 1;
  gpu_mmu->Caps.Flags.CacheCoherentMemorySupported = 1;
  gpu_mmu->Caps.VirtualAddressBitCount = 48;
  return kSuccess;
}

NTSTATUS APIENTRY FakeCreateDevice(D3DKMT_CREATEDEVICE* create) {
  current_state->operations.push_back(Operation::kCreateDevice);
  EXPECT_EQ(create->hAdapter, 0x08u);
  create->hDevice = 0x10;
  return kSuccess;
}

NTSTATUS APIENTRY FakeDestroyDevice(const D3DKMT_DESTROYDEVICE* destroy) {
  current_state->operations.push_back(Operation::kDestroyDevice);
  EXPECT_EQ(destroy->hDevice, 0x10u);
  ++current_state->device_destroy_success_count;
  return kSuccess;
}

NTSTATUS APIENTRY FakeGetDeviceState(D3DKMT_GETDEVICESTATE* query) {
  if (!current_state->fault) {
    ADD_FAILURE() << "unexpected device-state query";
    return kFailure;
  }
  EXPECT_EQ(query->hDevice, 0x10u);
  EXPECT_EQ(query->StateType, D3DKMT_DEVICESTATE_PAGE_FAULT);
  query->PageFaultState = *current_state->fault;
  return current_state->fault_status;
}

NTSTATUS APIENTRY FakeCreatePagingQueue(D3DKMT_CREATEPAGINGQUEUE* create) {
  current_state->operations.push_back(Operation::kCreatePagingQueue);
  EXPECT_EQ(create->hDevice, 0x10u);
  create->hPagingQueue = 0x20;
  create->hSyncObject = current_state->paging_sync_object;
  create->FenceValueCPUVirtualAddress =
      const_cast<uint64_t*>(&current_state->paging_progress);
  return kSuccess;
}

NTSTATUS APIENTRY FakeDestroyPagingQueue(D3DDDI_DESTROYPAGINGQUEUE* destroy) {
  current_state->operations.push_back(Operation::kDestroyPagingQueue);
  EXPECT_EQ(destroy->hPagingQueue, 0x20u);
  if (current_state->paging_queue_destroy_failures_remaining != 0) {
    --current_state->paging_queue_destroy_failures_remaining;
    return kFailure;
  }
  ++current_state->paging_queue_destroy_success_count;
  return kSuccess;
}

NTSTATUS APIENTRY FakeCloseAdapter(const D3DKMT_CLOSEADAPTER* close) {
  current_state->operations.push_back(Operation::kCloseAdapter);
  EXPECT_EQ(close->hAdapter, 0x08u);
  ++current_state->adapter_close_success_count;
  return kSuccess;
}

NTSTATUS APIENTRY
FakeQuerySharedResource(D3DKMT_QUERYRESOURCEINFOFROMNTHANDLE*) {
  ADD_FAILURE() << "resource query is not part of capability discovery";
  return kFailure;
}

NTSTATUS APIENTRY FakeOpenSharedResource(D3DKMT_OPENRESOURCEFROMNTHANDLE*) {
  ADD_FAILURE() << "resource open is not part of capability discovery";
  return kFailure;
}

HRESULT WINAPI FakeCreateDxgiFactory(REFIID, void**) {
  ADD_FAILURE() << "DXGI creation is not part of capability discovery";
  return E_FAIL;
}

HRESULT WINAPI FakeCreateD3d12Device(IUnknown*, D3D_FEATURE_LEVEL, REFIID,
                                     void**) {
  ADD_FAILURE() << "D3D12 creation is not part of capability discovery";
  return E_FAIL;
}

class WindowsGpuDeviceRollbackTest
    : public ::testing::TestWithParam<amdf_native_lifetime_t> {
 protected:
  void SetUp() override {
    current_state = &state_;
    instance_.host_allocator = {
        .user_data = &state_,
        .allocate = Allocate,
        .free = Free,
    };
    instance_.kmt.query_adapter_info = FakeQueryAdapterInfo;
    instance_.kmt.create_device = FakeCreateDevice;
    instance_.kmt.destroy_device = FakeDestroyDevice;
    instance_.kmt.get_device_state = FakeGetDeviceState;
    instance_.kmt.create_paging_queue = FakeCreatePagingQueue;
    instance_.kmt.destroy_paging_queue = FakeDestroyPagingQueue;
    instance_.kmt.query_resource_info_from_handle = FakeQuerySharedResource;
    instance_.kmt.open_resource_from_handle = FakeOpenSharedResource;
    instance_.kmt.close_adapter = FakeCloseAdapter;
    instance_.d3d12.create_dxgi_factory_1 = FakeCreateDxgiFactory;
    instance_.d3d12.create_device = FakeCreateD3d12Device;

    ASSERT_EQ(amdf_calloc(instance_.host_allocator, sizeof(*endpoint_),
                          amdf_alignof(amdf_platform_endpoint_t),
                          reinterpret_cast<void**>(&endpoint_)),
              AMDF_STATUS_OK);
    endpoint_->instance = &instance_;
    endpoint_->adapter = 0x08;
    endpoint_->physical_adapter_index = 0;

    amdf_test_wddm_provider_reset();
  }

  void TearDown() override {
    if (endpoint_ != nullptr) {
      EXPECT_EQ(amdf_platform_endpoint_close(endpoint_), AMDF_STATUS_OK);
      endpoint_ = nullptr;
    }
    EXPECT_EQ(state_.live_allocation_count, 0u);
    current_state = nullptr;
  }

  // Native dependencies and construction/teardown observations.
  FakeKmtState state_;
  // Platform instance owning the injected KMT table.
  amdf_platform_instance_t instance_ = {};
  // Live endpoint owned through native construction rollback.
  amdf_platform_endpoint_t* endpoint_ = nullptr;
};

TEST_P(WindowsGpuDeviceRollbackTest, AdapterQueryPreservesAtomicUpdateWidth) {
  for (bool supported : {false, true}) {
    state_.atomic_update_64 = supported;
    state_.operations.clear();
    amdf_gpu_dxg_memory_capabilities_t capabilities = {};
    ASSERT_EQ(amdf_gpu_wddm_query_memory_capabilities(endpoint_, &capabilities),
              AMDF_STATUS_OK);
    EXPECT_EQ(capabilities.atomic_update_64_supported, supported ? 1u : 0u);
    EXPECT_EQ(capabilities.cache_coherent_memory_supported, 1u);
    EXPECT_EQ(capabilities.virtual_address_bit_count, 48u);
    EXPECT_EQ(state_.operations,
              (std::vector<Operation>{Operation::kQueryMemoryCapabilities,
                                      Operation::kQueryStoreCapabilities}));
  }
  EXPECT_EQ(amdf_test_wddm_provider_query_adapter_open_success_count(), 0u);
}

TEST_P(WindowsGpuDeviceRollbackTest,
       AdapterQueryReportsPlatformMemoryCapabilities) {
  amdf_gpu_dxg_memory_capabilities_t capabilities = {};
  ASSERT_EQ(amdf_gpu_wddm_query_memory_capabilities(endpoint_, &capabilities),
            AMDF_STATUS_OK);
  EXPECT_EQ(capabilities.host_registration_granularity, AMDF_GPU_DXG_PAGE_SIZE);
  EXPECT_EQ(capabilities.d3d12_resource_supported, 1u);

  instance_.kmt.open_resource_from_handle = nullptr;
  ASSERT_EQ(amdf_gpu_wddm_query_memory_capabilities(endpoint_, &capabilities),
            AMDF_STATUS_OK);
  EXPECT_EQ(capabilities.d3d12_resource_supported, 0u);
  instance_.kmt.open_resource_from_handle = FakeOpenSharedResource;
  instance_.d3d12.create_device = nullptr;
  ASSERT_EQ(amdf_gpu_wddm_query_memory_capabilities(endpoint_, &capabilities),
            AMDF_STATUS_OK);
  EXPECT_EQ(capabilities.d3d12_resource_supported, 0u);
}

TEST_P(WindowsGpuDeviceRollbackTest,
       CapabilityQueryFailureDoesNotPublishOrCreateNativeDevice) {
  for (Operation failure : {Operation::kQueryMemoryCapabilities,
                            Operation::kQueryStoreCapabilities}) {
    SCOPED_TRACE(static_cast<int>(failure));
    state_.operations.clear();
    state_.memory_capabilities_status =
        failure == Operation::kQueryMemoryCapabilities ? kFailure : kSuccess;
    state_.store_capabilities_status =
        failure == Operation::kQueryStoreCapabilities ? kFailure : kSuccess;
    amdf_gpu_umd_device_t* device =
        reinterpret_cast<amdf_gpu_umd_device_t*>(uintptr_t{1});
    amdf_gpu_umd_device_result_t result;
    std::memset(&result, 0xA5, sizeof(result));
    const amdf_gpu_umd_device_result_t original = result;

    EXPECT_EQ(
        amdf_gpu_umd_device_create(nullptr, endpoint_, instance_.host_allocator,
                                   GetParam(), &device, &result),
        amdf_kmt_make_status(kFailure));
    EXPECT_EQ(reinterpret_cast<uintptr_t>(device), uintptr_t{1});
    EXPECT_EQ(std::memcmp(&result, &original, sizeof(result)), 0);
    std::vector<Operation> expected = {Operation::kQueryMemoryCapabilities};
    if (failure == Operation::kQueryStoreCapabilities) {
      expected.push_back(Operation::kQueryStoreCapabilities);
    }
    EXPECT_EQ(state_.operations, expected);
    EXPECT_EQ(amdf_test_wddm_provider_query_adapter_open_success_count(), 0u);
    EXPECT_EQ(amdf_test_wddm_provider_query_adapter_close_attempt_count(), 0u);
  }
}

TEST_P(WindowsGpuDeviceRollbackTest,
       FailedBridgeRollbackLeavesNoEndpointCleanupObligation) {
  amdf_gpu_umd_device_t* device =
      reinterpret_cast<amdf_gpu_umd_device_t*>(uintptr_t{1});
  amdf_gpu_umd_device_result_t result;
  std::memset(&result, 0xA5, sizeof(result));
  const amdf_gpu_umd_device_result_t original = result;

  const amdf_status_t status =
      amdf_gpu_umd_device_create(nullptr, endpoint_, instance_.host_allocator,
                                 GetParam(), &device, &result);

  EXPECT_EQ(amdf_status_code(status), AMDF_STATUS_CODE_BUSY);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(device), uintptr_t{1});
  EXPECT_EQ(std::memcmp(&result, &original, sizeof(result)), 0);
  EXPECT_EQ(state_.live_allocation_count, 1u);
  EXPECT_EQ(state_.operations,
            (std::vector<Operation>{Operation::kQueryMemoryCapabilities,
                                    Operation::kQueryStoreCapabilities,
                                    Operation::kCreateDevice,
                                    Operation::kCreatePagingQueue}));
  EXPECT_EQ(amdf_test_wddm_provider_query_adapter_open_success_count(), 1u);
  EXPECT_EQ(amdf_test_wddm_provider_query_adapter_close_attempt_count(), 1u);
  EXPECT_EQ(amdf_test_wddm_provider_query_adapter_close_success_count(), 0u);
  EXPECT_EQ(state_.paging_queue_destroy_success_count, 0u);
  EXPECT_EQ(state_.device_destroy_success_count, 0u);
  EXPECT_EQ(state_.adapter_close_success_count, 0u);

  EXPECT_EQ(amdf_platform_endpoint_close(endpoint_), AMDF_STATUS_OK);
  endpoint_ = nullptr;
  EXPECT_EQ(state_.operations,
            (std::vector<Operation>{
                Operation::kQueryMemoryCapabilities,
                Operation::kQueryStoreCapabilities, Operation::kCreateDevice,
                Operation::kCreatePagingQueue, Operation::kCloseAdapter}));
  EXPECT_EQ(amdf_test_wddm_provider_query_adapter_close_attempt_count(), 1u);
  EXPECT_EQ(amdf_test_wddm_provider_query_adapter_close_success_count(), 0u);
  EXPECT_EQ(state_.paging_queue_destroy_success_count, 0u);
  EXPECT_EQ(state_.device_destroy_success_count, 0u);
  EXPECT_EQ(state_.adapter_close_success_count, 1u);
  EXPECT_EQ(state_.live_allocation_count, 0u);
}

TEST_P(WindowsGpuDeviceRollbackTest,
       FailedPagingRollbackLeavesNoEndpointCleanupObligation) {
  amdf_test_wddm_provider_set_adapter_close_failures(0);
  amdf_gpu_umd_device_t* device =
      reinterpret_cast<amdf_gpu_umd_device_t*>(uintptr_t{1});
  amdf_gpu_umd_device_result_t result;
  std::memset(&result, 0xA5, sizeof(result));
  const amdf_gpu_umd_device_result_t original = result;
  EXPECT_EQ(
      amdf_gpu_umd_device_create(nullptr, endpoint_, instance_.host_allocator,
                                 GetParam(), &device, &result),
      amdf_kmt_make_status(kFailure));
  EXPECT_EQ(reinterpret_cast<uintptr_t>(device), uintptr_t{1});
  EXPECT_EQ(std::memcmp(&result, &original, sizeof(result)), 0);
  EXPECT_EQ(state_.live_allocation_count, 1u);
  EXPECT_EQ(amdf_platform_endpoint_close(endpoint_), AMDF_STATUS_OK);
  endpoint_ = nullptr;
  EXPECT_EQ(state_.operations,
            (std::vector<Operation>{
                Operation::kQueryMemoryCapabilities,
                Operation::kQueryStoreCapabilities, Operation::kCreateDevice,
                Operation::kCreatePagingQueue, Operation::kDestroyPagingQueue,
                Operation::kCloseAdapter}));
  EXPECT_EQ(amdf_test_wddm_provider_query_adapter_close_attempt_count(), 1u);
  EXPECT_EQ(amdf_test_wddm_provider_query_adapter_close_success_count(), 1u);
  EXPECT_EQ(state_.paging_queue_destroy_success_count, 0u);
  EXPECT_EQ(state_.device_destroy_success_count, 0u);
  EXPECT_EQ(state_.live_allocation_count, 0u);
}

TEST_P(WindowsGpuDeviceRollbackTest, SamplesFaultOnOwnedLogicalDevice) {
  amdf_test_wddm_provider_set_adapter_close_failures(0);
  state_.paging_queue_destroy_failures_remaining = 0;
  state_.paging_sync_object = 0x30;
  amdf_gpu_umd_device_t* device = nullptr;
  amdf_gpu_umd_device_result_t result = {};
  ASSERT_EQ(
      amdf_gpu_umd_device_create(nullptr, endpoint_, instance_.host_allocator,
                                 GetParam(), &device, &result),
      AMDF_STATUS_OK);
  EXPECT_NE(result.features & AMDF_GPU_DEVICE_FEATURE_FAULT_INFO, 0u);

  D3DKMT_DEVICEPAGEFAULT_STATE fault = {};
  state_.fault = &fault;
  amdf_gpu_device_fault_info_t info = {
      .type = AMDF_STRUCTURE_TYPE_GPU_DEVICE_FAULT_INFO,
      .structure_size = sizeof(info),
  };
  EXPECT_EQ(amdf_gpu_umd_device_query_fault_info(device, &info),
            amdf_make_api_status(AMDF_STATUS_CODE_NOT_FOUND));
  fault.PageFaultFlags = static_cast<DXGK_PAGE_FAULT_FLAGS>(
      DXGK_PAGE_FAULT_ADAPTER_RESET_REQUIRED |
      DXGK_PAGE_FAULT_FATAL_HARDWARE_ERROR);
  fault.FaultedVirtualAddress = UINT64_C(0x12345678000);
  EXPECT_EQ(amdf_gpu_umd_device_query_fault_info(device, &info),
            AMDF_STATUS_OK);
  EXPECT_EQ(info.kind, AMDF_GPU_FAULT_KIND_PAGE_FAULT);
  EXPECT_EQ(info.flags, AMDF_GPU_FAULT_FLAG_ADDRESS_VALID |
                            AMDF_GPU_FAULT_FLAG_ADAPTER_RESET_REQUIRED |
                            AMDF_GPU_FAULT_FLAG_FATAL_HARDWARE_ERROR);
  EXPECT_EQ(info.virtual_address, fault.FaultedVirtualAddress);
  const auto saved = info;
  fault = {};
  fault.FaultErrorCode.GeneralErrorCode =
      DXGK_GENERAL_ERROR_INVALID_INSTRUCTION;
  state_.fault_status = kFailure;
  EXPECT_EQ(amdf_gpu_umd_device_query_fault_info(device, &info),
            amdf_kmt_make_status(kFailure));
  EXPECT_EQ(std::memcmp(&info, &saved, sizeof(info)), 0);
  state_.fault = nullptr;
  EXPECT_EQ(amdf_gpu_umd_device_destroy(device), AMDF_STATUS_OK);
}

TEST_P(WindowsGpuDeviceRollbackTest,
       ExplicitDestroyFailurePreservesPublishedDevice) {
  amdf_test_wddm_provider_set_adapter_close_failures(0);
  state_.paging_sync_object = 0x30;
  amdf_gpu_umd_device_t* device = nullptr;
  amdf_gpu_umd_device_result_t result = {};
  ASSERT_EQ(
      amdf_gpu_umd_device_create(nullptr, endpoint_, instance_.host_allocator,
                                 GetParam(), &device, &result),
      AMDF_STATUS_OK);
  EXPECT_EQ(result.memory.flags, AMDF_MEMORY_SCOPE_FLAG_SYSTEM_BACKED);
  EXPECT_EQ(amdf_gpu_umd_device_destroy(device),
            amdf_kmt_make_status(kFailure));
  EXPECT_EQ(state_.live_allocation_count, 2u);
  EXPECT_EQ(state_.device_destroy_success_count, 0u);
  EXPECT_EQ(amdf_gpu_umd_device_destroy(device), AMDF_STATUS_OK);
  EXPECT_EQ(amdf_test_wddm_provider_query_adapter_close_attempt_count(), 1u);
  EXPECT_EQ(state_.paging_queue_destroy_success_count, 1u);
  EXPECT_EQ(state_.device_destroy_success_count, 1u);
  EXPECT_EQ(state_.live_allocation_count, 1u);
}

TEST_P(WindowsGpuDeviceRollbackTest,
       DiscreteScopeCapacityIsCompleteBeforeDevicePublication) {
  amdf_test_wddm_provider_set_adapter_close_failures(0);
  amdf_test_wddm_provider_set_discrete(1);
  state_.paging_sync_object = 0x30;
  state_.paging_queue_destroy_failures_remaining = 0;
  amdf_gpu_umd_device_t* device = nullptr;
  amdf_gpu_umd_device_result_t result = {};
  ASSERT_EQ(
      amdf_gpu_umd_device_create(nullptr, endpoint_, instance_.host_allocator,
                                 GetParam(), &device, &result),
      AMDF_STATUS_OK);
  EXPECT_EQ(result.memory.flags, 0u);
  EXPECT_EQ(result.memory.capacity_byte_length, UINT64_C(8) << 30);
  EXPECT_EQ(state_.operations.back(), Operation::kQueryLocalCapacity);
  EXPECT_EQ(amdf_gpu_umd_device_destroy(device), AMDF_STATUS_OK);
}

TEST_P(WindowsGpuDeviceRollbackTest,
       FailedScopeCapacityRollsBackWithoutPublishingDevice) {
  amdf_test_wddm_provider_set_adapter_close_failures(0);
  amdf_test_wddm_provider_set_discrete(1);
  state_.paging_sync_object = 0x30;
  state_.paging_queue_destroy_failures_remaining = 0;
  state_.local_capacity_status = kFailure;
  auto* device = reinterpret_cast<amdf_gpu_umd_device_t*>(uintptr_t{1});
  amdf_gpu_umd_device_result_t result;
  std::memset(&result, 0xA5, sizeof(result));
  const auto original = result;
  EXPECT_EQ(
      amdf_gpu_umd_device_create(nullptr, endpoint_, instance_.host_allocator,
                                 GetParam(), &device, &result),
      amdf_kmt_make_status(kFailure));
  EXPECT_EQ(reinterpret_cast<uintptr_t>(device), uintptr_t{1});
  EXPECT_EQ(std::memcmp(&result, &original, sizeof(result)), 0);
  EXPECT_EQ(state_.paging_queue_destroy_success_count, 1u);
  EXPECT_EQ(state_.device_destroy_success_count, 1u);
  EXPECT_EQ(amdf_test_wddm_provider_query_adapter_close_success_count(), 1u);
  EXPECT_EQ(state_.live_allocation_count, 1u);
}

INSTANTIATE_TEST_SUITE_P(NativeLifetime, WindowsGpuDeviceRollbackTest,
                         ::testing::Values(AMDF_NATIVE_LIFETIME_PROCESS,
                                           AMDF_NATIVE_LIFETIME_INSTANCE));

}  // namespace
