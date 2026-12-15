// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/gpu/umd/wddm/kernel_queue.h"

#include <ntstatus.h>

#include <vector>

#include "gtest/gtest.h"
#include "libamdf/src/allocator.h"
#include "libamdf/src/gpu/umd/wddm/device.h"
#include "libamdf/src/gpu/umd/wddm/memory.h"
#include "libamdf/src/wait.h"

namespace {

struct FakeQueueState {
  // Mapped completion storage owned by the native queue dependency.
  volatile uint64_t progress = 0;
  // Native queue creation result before any queue is published.
  NTSTATUS create_status = STATUS_SUCCESS;
  // Native submission rejection selected by the test.
  NTSTATUS submit_status = STATUS_SUCCESS;
  // Native completion-signal result after command acceptance.
  NTSTATUS signal_status = STATUS_SUCCESS;
  // Native CPU wait registration result selected by the test.
  NTSTATUS wait_status = STATUS_SUCCESS;
  // Native teardown result returned by the provider dependency.
  NTSTATUS destroy_status = STATUS_SUCCESS;
  // Device execution state returned by cold-path diagnosis.
  D3DKMT_DEVICEEXECUTION_STATE execution_state = D3DKMT_DEVICEEXECUTION_ACTIVE;
  // Number of final provider release calls.
  uint32_t destroy_count = 0;
  // Host queue metadata still owned by the production provider.
  uint32_t live_allocation_count = 0;
  // Total provider allocations, including allocations freed before return.
  uint32_t allocation_count = 0;
  // Command family selected by the parameterized native fixture.
  amdf_dxg_provider_gpu_queue_command_type_t command_type =
      AMDF_DXG_PROVIDER_GPU_QUEUE_COMMAND_TYPE_PM4;
  // Progress published concurrently with a failed wait registration.
  uint64_t progress_on_wait_error = 0;
  // Explicit fence value published by a successful native wait, or zero to
  // publish its requested point.
  uint64_t progress_on_wait_success = 0;
  // Values assigned to actual native submission attempts.
  std::vector<uint64_t> submitted_values;
  // Number of native wait registration attempts.
  uint32_t wait_count = 0;
  // Event retained by an accepted wait whose completion is supplied later.
  HANDLE deferred_wait_event = nullptr;
  // Number of cold-path device-state diagnostics.
  uint32_t diagnostic_count = 0;
  // Native mapping publication outcome.
  NTSTATUS mapping_status = STATUS_SUCCESS;
  // Native dependency publication outcome after mapping acceptance.
  NTSTATUS ordering_status = STATUS_SUCCESS;
  // Predecessor observed by native mapping publication.
  uint64_t mapping_predecessor = 0;
  // Queue wait point, absent when mapping publication was rejected.
  uint64_t ordering_point = 0;
};

FakeQueueState* current_state = nullptr;

void* AMDF_CALL Allocate(void* user_data, uint64_t byte_length,
                         uint64_t minimum_alignment) {
  const auto allocator = amdf_allocator_system();
  void* pointer =
      allocator.allocate(allocator.user_data, byte_length, minimum_alignment);
  if (pointer != nullptr) {
    ++static_cast<FakeQueueState*>(user_data)->live_allocation_count;
    ++static_cast<FakeQueueState*>(user_data)->allocation_count;
  }
  return pointer;
}

void AMDF_CALL Free(void* user_data, void* allocation) {
  if (allocation == nullptr) {
    return;
  }
  --static_cast<FakeQueueState*>(user_data)->live_allocation_count;
  const auto allocator = amdf_allocator_system();
  allocator.free(allocator.user_data, allocation);
}

amdf_dxg_provider_result_t FakeCreateQueue(
    amdf_dxg_provider_gpu_adapter_t* adapter,
    const amdf_dxg_provider_gpu_kernel_queue_create_info_t* create_info,
    amdf_dxg_provider_gpu_kernel_queue_t** out_queue,
    amdf_dxg_provider_gpu_kernel_queue_info_t* out_info,
    uint32_t* out_native_status) {
  auto* state = reinterpret_cast<FakeQueueState*>(adapter);
  EXPECT_EQ(create_info->device_handle, 0x10u);
  EXPECT_EQ(create_info->command_type, state->command_type);
  if (state->create_status != STATUS_SUCCESS) {
    *out_native_status = static_cast<uint32_t>(state->create_status);
    return AMDF_DXG_PROVIDER_RESULT_NATIVE_FAILURE;
  }
  *out_info = {};
  out_info->command_buffer_alignment = 4;
  out_info->maximum_command_buffer_byte_length = 4096;
  out_info->progress_fence_handle = 0x20;
  out_info->progress_fence_pointer = &state->progress;
  out_info->progress_fence_device_address = 0x10000;
  out_info->context_handle = 0x30;
  out_info->queue_handle = 0x40;
  out_info->wddm = {
      .type = AMDF_STRUCTURE_TYPE_GPU_WDDM_KERNEL_QUEUE_INFO,
      .structure_size = sizeof(out_info->wddm),
      .compute_preemption_status = AMDF_STATUS_OK,
      .compute_preemption_granularity =
          AMDF_GPU_WDDM_COMPUTE_PREEMPTION_GRANULARITY_THREAD,
      .scheduler_id = 11,
      .node_ordinal = 3,
      .flags = AMDF_GPU_WDDM_KERNEL_QUEUE_FLAG_HARDWARE_SCHEDULING,
  };
  *out_native_status = 0;
  *out_queue = reinterpret_cast<amdf_dxg_provider_gpu_kernel_queue_t*>(state);
  return AMDF_DXG_PROVIDER_RESULT_SUCCESS;
}

amdf_dxg_provider_result_t FakeSubmitQueue(
    amdf_dxg_provider_gpu_kernel_queue_t* queue, uint64_t command_address,
    uint64_t command_byte_length, uint64_t progress_value,
    uint32_t* out_accepted, uint32_t* out_native_status) {
  auto* state = reinterpret_cast<FakeQueueState*>(queue);
  EXPECT_EQ(command_address, 0x20000u);
  EXPECT_EQ(command_byte_length, 64u);
  state->submitted_values.push_back(progress_value);
  *out_accepted = state->submit_status == STATUS_SUCCESS;
  const NTSTATUS status =
      *out_accepted ? state->signal_status : state->submit_status;
  *out_native_status = static_cast<uint32_t>(status);
  return status == STATUS_SUCCESS ? AMDF_DXG_PROVIDER_RESULT_SUCCESS
                                  : AMDF_DXG_PROVIDER_RESULT_NATIVE_FAILURE;
}

amdf_dxg_provider_result_t FakeDestroyQueue(
    amdf_dxg_provider_gpu_kernel_queue_t* queue, uint32_t* out_native_status) {
  auto* state = reinterpret_cast<FakeQueueState*>(queue);
  ++state->destroy_count;
  *out_native_status = static_cast<uint32_t>(state->destroy_status);
  return state->destroy_status == STATUS_SUCCESS
             ? AMDF_DXG_PROVIDER_RESULT_SUCCESS
             : AMDF_DXG_PROVIDER_RESULT_NATIVE_FAILURE;
}

NTSTATUS APIENTRY FakeGetDeviceState(D3DKMT_GETDEVICESTATE* query) {
  ++current_state->diagnostic_count;
  query->ExecutionState = current_state->execution_state;
  return STATUS_SUCCESS;
}

NTSTATUS APIENTRY
FakeWaitFromCpu(const D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMCPU* wait) {
  ++current_state->wait_count;
  EXPECT_EQ(wait->hDevice, 0x10u);
  EXPECT_EQ(wait->ObjectCount, 1u);
  EXPECT_EQ(wait->ObjectHandleArray[0], 0x20u);
  EXPECT_EQ(wait->Flags.Value, 0u);
  EXPECT_NE(wait->hAsyncEvent, nullptr);
  if (current_state->wait_status == STATUS_SUCCESS) {
    current_state->progress = current_state->progress_on_wait_success != 0
                                  ? current_state->progress_on_wait_success
                                  : wait->FenceValueArray[0];
    EXPECT_TRUE(SetEvent(wait->hAsyncEvent));
  } else {
    current_state->progress = current_state->progress_on_wait_error;
  }
  return current_state->wait_status;
}

class WindowsGpuKernelQueueTest
    : public ::testing::TestWithParam<amdf_queue_command_type_t> {
 protected:
  void SetUp() override {
    current_state = &state_;
    state_.command_type = GetParam() == AMDF_QUEUE_COMMAND_TYPE_GPU_PM4
                              ? AMDF_DXG_PROVIDER_GPU_QUEUE_COMMAND_TYPE_PM4
                              : AMDF_DXG_PROVIDER_GPU_QUEUE_COMMAND_TYPE_SDMA;
    provider_.gpu_kernel_queue_create = FakeCreateQueue;
    provider_.gpu_kernel_queue_submit = FakeSubmitQueue;
    provider_.gpu_kernel_queue_destroy = FakeDestroyQueue;
    kmt_.get_device_state = FakeGetDeviceState;
    kmt_.wait_from_cpu = FakeWaitFromCpu;
    kmt_.update_gpu_virtual_address =
        [](const D3DKMT_UPDATEGPUVIRTUALADDRESS* update) {
          EXPECT_EQ(update->hDevice, 0x10u);
          EXPECT_EQ(update->hContext, 0x30u);
          EXPECT_EQ(update->hFenceObject, 0x20u);
          EXPECT_EQ(update->Flags.DoNotWait, 0u);
          current_state->mapping_predecessor = update->FenceValue;
          return current_state->mapping_status;
        };
    kmt_.wait_on_hardware_queue =
        [](const D3DKMT_SUBMITWAITFORSYNCOBJECTSTOHWQUEUE* wait) {
          EXPECT_EQ(wait->hHwQueue, 0x40u);
          EXPECT_EQ(wait->ObjectCount, 1u);
          EXPECT_EQ(wait->ObjectHandleArray[0], 0x20u);
          current_state->ordering_point = wait->FenceValueArray[0];
          return current_state->ordering_status;
        };
    device_.host_allocator = {&state_, Allocate, nullptr, Free};
    device_.device = 0x10;
    device_.kmt = &kmt_;
    device_.provider_adapter.api = &provider_;
    device_.provider_adapter.native =
        reinterpret_cast<amdf_dxg_provider_gpu_adapter_t*>(&state_);
    amdf_kmt_device_status_initialize(&device_.status);
    ASSERT_EQ(amdf_gpu_umd_kernel_queue_create(&device_, GetParam(), &queue_),
              AMDF_STATUS_OK);
  }

  void TearDown() override {
    // This fixture submits no hardware work. Publish the dependency's final
    // retirement before invoking production teardown of an idle native queue.
    if (!state_.submitted_values.empty()) {
      state_.progress = state_.submitted_values.back();
    }
    if (queue_) {
      EXPECT_EQ(amdf_gpu_umd_kernel_queue_destroy(queue_), AMDF_STATUS_OK);
    }
    EXPECT_EQ(state_.live_allocation_count, 0u);
    if (event_.payload.native_handle != nullptr) {
      EXPECT_TRUE(CloseHandle(event_.payload.native_handle));
    }
    current_state = nullptr;
  }

  amdf_status_t Submit(uint64_t submission) {
    return amdf_gpu_umd_kernel_queue_submit(queue_, 0x20000, 64, submission);
  }

  void CreateNotificationEvent() {
    event_.type = AMDF_NATIVE_EVENT_TYPE_WIN32_EVENT;
    event_.payload.native_handle = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    ASSERT_NE(event_.payload.native_handle, nullptr);
  }

  amdf_status_t Notify(uint64_t submission) {
    return amdf_gpu_umd_kernel_queue_request_notification(queue_, submission,
                                                          &event_);
  }

  // Caller-owned event kept alive through native queue teardown.
  amdf_native_event_t event_ = {};
  // Native dependency responses, with no hardware access.
  FakeQueueState state_;
  // Existing provider table seam, not a replacement queue implementation.
  amdf_dxg_provider_api_t provider_ = {};
  // Native KMT procedures needed by the production UMD wait path.
  amdf_kmt_api_t kmt_ = {};
  // Device state consumed directly by the production queue.
  amdf_gpu_umd_device_t device_ = {};
  // Production UMD queue under test.
  amdf_gpu_umd_kernel_queue_t* queue_ = nullptr;
};

TEST_P(WindowsGpuKernelQueueTest, ScalarMappingRemovalStopsSubmission) {
  device_.paging_queue = 0x50;
  const auto memory = amdf_gpu_wddm_memory_device(&device_);
  kmt_.map_gpu_virtual_address = [](D3DDDI_MAPGPUVIRTUALADDRESS* map) {
    EXPECT_EQ(map->hPagingQueue, 0x50u);
    return STATUS_DEVICE_REMOVED;
  };
  uint64_t address = 0;
  uint64_t fence = 0;
  const amdf_status_t lost = amdf_kmt_make_status(STATUS_DEVICE_REMOVED);
  EXPECT_EQ(memory.native_api->map_allocation(
                memory.native_context, memory.paging_queue_handle, 0x100000,
                0x20, 0, 65536, AMDF_MEMORY_ACCESS_READ, &address, &fence),
            lost);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_terminal_status(queue_), lost);
  EXPECT_EQ(Submit(1), lost);
  EXPECT_TRUE(state_.submitted_values.empty());
  EXPECT_EQ(state_.diagnostic_count, 0u);
}

TEST_P(WindowsGpuKernelQueueTest, ResidencyRejectionStopsOnlyAFailedDevice) {
  device_.paging_queue = 0x50;
  const auto memory = amdf_gpu_wddm_memory_device(&device_);
  kmt_.make_resident = [](D3DDDI_MAKERESIDENT* resident) {
    EXPECT_EQ(resident->hPagingQueue, 0x50u);
    return STATUS_NO_MEMORY;
  };
  auto make_resident = [&]() {
    const uint32_t handle = 0x20;
    uint32_t resident_count = 0;
    uint64_t fence = 0;
    return memory.native_api->make_resident(memory.native_context,
                                            memory.paging_queue_handle, 1,
                                            &handle, &resident_count, &fence);
  };
  EXPECT_EQ(make_resident(), amdf_kmt_make_status(STATUS_NO_MEMORY));
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_terminal_status(queue_),
            AMDF_STATUS_OK);
  state_.execution_state = D3DKMT_DEVICEEXECUTION_HUNG;
  const amdf_status_t hung = amdf_make_status(
      AMDF_STATUS_DOMAIN_D3DKMT_DEVICE_EXECUTION, D3DKMT_DEVICEEXECUTION_HUNG);
  EXPECT_EQ(make_resident(), hung);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_terminal_status(queue_), hung);
  EXPECT_EQ(Submit(1), hung);
  EXPECT_TRUE(state_.submitted_values.empty());
  EXPECT_EQ(state_.diagnostic_count, 2u);
}

TEST_P(WindowsGpuKernelQueueTest, CreationDiagnosesSharedDeviceFailure) {
  auto* output = queue_;
  EXPECT_EQ(state_.diagnostic_count, 0u);
  state_.create_status = STATUS_UNSUCCESSFUL;
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_create(&device_, GetParam(), &output),
            amdf_kmt_make_status(STATUS_UNSUCCESSFUL));
  EXPECT_EQ(output, queue_);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_terminal_status(queue_),
            AMDF_STATUS_OK);
  EXPECT_EQ(state_.diagnostic_count, 1u);

  state_.execution_state = D3DKMT_DEVICEEXECUTION_HUNG;
  const auto failure = amdf_make_status(
      AMDF_STATUS_DOMAIN_D3DKMT_DEVICE_EXECUTION, D3DKMT_DEVICEEXECUTION_HUNG);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_create(&device_, GetParam(), &output),
            failure);
  EXPECT_EQ(output, queue_);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_terminal_status(queue_), failure);
  EXPECT_EQ(state_.diagnostic_count, 2u);
  const uint32_t allocations = state_.allocation_count;
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_create(&device_, GetParam(), &output),
            failure);
  EXPECT_EQ(output, queue_);
  EXPECT_EQ(state_.allocation_count, allocations);
  EXPECT_EQ(state_.diagnostic_count, 2u);
}

TEST_P(WindowsGpuKernelQueueTest,
       ProgressObservationRequiresCacheableLiveMapping) {
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_progress_address(queue_), nullptr);
  device_.memory_capabilities.cache_coherent_memory_supported = 1;
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_progress_address(queue_),
            &state_.progress);
  ASSERT_EQ(amdf_gpu_umd_kernel_queue_inactivate(queue_), AMDF_STATUS_OK);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_progress_address(queue_), nullptr);
}

TEST_P(WindowsGpuKernelQueueTest,
       SchedulingInfoIsCachedAcrossNativeInactivation) {
  amdf_gpu_wddm_kernel_queue_info_t info = {};
  ASSERT_EQ(amdf_gpu_umd_kernel_queue_query_wddm_info(queue_, &info),
            AMDF_STATUS_OK);
  EXPECT_EQ(info.compute_preemption_status, AMDF_STATUS_OK);
  EXPECT_EQ(info.compute_preemption_granularity,
            AMDF_GPU_WDDM_COMPUTE_PREEMPTION_GRANULARITY_THREAD);
  EXPECT_EQ(info.scheduler_id, 11u);
  EXPECT_EQ(info.node_ordinal, 3u);
  EXPECT_EQ(info.flags, AMDF_GPU_WDDM_KERNEL_QUEUE_FLAG_HARDWARE_SCHEDULING);

  ASSERT_EQ(amdf_gpu_umd_kernel_queue_inactivate(queue_), AMDF_STATUS_OK);
  info = {};
  ASSERT_EQ(amdf_gpu_umd_kernel_queue_query_wddm_info(queue_, &info),
            AMDF_STATUS_OK);
  EXPECT_EQ(info.scheduler_id, 11u);
  EXPECT_EQ(info.node_ordinal, 3u);
}

TEST_P(WindowsGpuKernelQueueTest,
       InactivationStopsNativeWorkAndPreservesCheckedProgress) {
  ASSERT_EQ(Submit(1), AMDF_STATUS_OK);
  ASSERT_EQ(amdf_gpu_umd_kernel_queue_inactivate(queue_), AMDF_STATUS_OK);
  EXPECT_EQ(state_.destroy_count, 1u);
  EXPECT_EQ(state_.live_allocation_count, 1u);
  state_.progress = UINT64_MAX;
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_progress(queue_), 0u);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_terminal_status(queue_),
            amdf_make_api_status(AMDF_STATUS_CODE_FAILED_PRECONDITION));
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_inactivate(queue_), AMDF_STATUS_OK);
  EXPECT_EQ(state_.destroy_count, 1u);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_destroy(queue_), AMDF_STATUS_OK);
  queue_ = nullptr;
  EXPECT_EQ(state_.destroy_count, 1u);
  EXPECT_EQ(state_.live_allocation_count, 0u);
}

TEST_P(WindowsGpuKernelQueueTest, InactivationPreservesOriginalDeviceFailure) {
  amdf_kmt_device_status_record_reset(&device_.status, device_.kmt,
                                      device_.device);
  const auto failure = amdf_make_api_status(AMDF_STATUS_CODE_DEVICE_LOST);
  ASSERT_EQ(amdf_gpu_umd_kernel_queue_query_terminal_status(queue_), failure);
  ASSERT_EQ(amdf_gpu_umd_kernel_queue_inactivate(queue_), AMDF_STATUS_OK);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_terminal_status(queue_), failure);
}

TEST_P(WindowsGpuKernelQueueTest, FailedInactivationNeverRetriesNativeRemoval) {
  ASSERT_EQ(Submit(1), AMDF_STATUS_OK);
  state_.destroy_status = STATUS_UNSUCCESSFUL;
  const amdf_status_t failure =
      amdf_make_status(AMDF_STATUS_DOMAIN_NTSTATUS,
                       static_cast<uint32_t>(state_.destroy_status));
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_inactivate(queue_), failure);
  EXPECT_EQ(state_.destroy_count, 1u);
  EXPECT_EQ(state_.live_allocation_count, 1u);
  state_.destroy_status = STATUS_SUCCESS;
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_inactivate(queue_), failure);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_destroy(queue_), failure);
  queue_ = nullptr;
  EXPECT_EQ(state_.destroy_count, 1u);
  EXPECT_EQ(state_.live_allocation_count, 0u);
}

TEST_P(WindowsGpuKernelQueueTest, NotificationUsesCallerEventAndStableFence) {
  ASSERT_NO_FATAL_FAILURE(CreateNotificationEvent());
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_notification_types(queue_),
            AMDF_NATIVE_EVENT_TYPE_BIT_WIN32_EVENT);
  ASSERT_EQ(Submit(1), AMDF_STATUS_OK);
  EXPECT_EQ(state_.wait_count, 0u);
  const uint32_t allocations = state_.allocation_count;
  EXPECT_EQ(Notify(1), AMDF_STATUS_OK);
  EXPECT_EQ(state_.wait_count, 1u);
  EXPECT_EQ(WaitForSingleObject(event_.payload.native_handle, 0),
            WAIT_OBJECT_0);
  EXPECT_EQ(WaitForSingleObject(event_.payload.native_handle, 0), WAIT_TIMEOUT);
  EXPECT_EQ(state_.allocation_count, allocations);
  EXPECT_EQ(state_.submitted_values, (std::vector<uint64_t>{1}));
  EXPECT_EQ(state_.diagnostic_count, 0u);
}

TEST_P(WindowsGpuKernelQueueTest,
       DeviceLossNotificationArmsResetSentinelWhileIdle) {
  ASSERT_NO_FATAL_FAILURE(CreateNotificationEvent());
  state_.progress_on_wait_success = UINT64_MAX;
  EXPECT_EQ(Notify(AMDF_KERNEL_QUEUE_NOTIFICATION_DEVICE_LOST), AMDF_STATUS_OK);
  EXPECT_EQ(state_.wait_count, 1u);
  EXPECT_EQ(state_.submitted_values.size(), 0u);
  EXPECT_EQ(WaitForSingleObject(event_.payload.native_handle, 0),
            WAIT_OBJECT_0);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_progress(queue_), 0u);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_terminal_status(queue_),
            amdf_make_api_status(AMDF_STATUS_CODE_DEVICE_LOST));
  EXPECT_EQ(state_.diagnostic_count, 1u);
}

TEST_P(WindowsGpuKernelQueueTest, CheckedAndCompletedPointsSignalImmediately) {
  ASSERT_NO_FATAL_FAILURE(CreateNotificationEvent());
  ASSERT_EQ(Submit(1), AMDF_STATUS_OK);
  state_.progress = 1;
  EXPECT_EQ(Notify(1), AMDF_STATUS_OK);
  EXPECT_EQ(WaitForSingleObject(event_.payload.native_handle, 0),
            WAIT_OBJECT_0);
  // An earlier checked point remains signalable after a later device reset.
  state_.progress = UINT64_MAX;
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_progress(queue_), 0u);
  EXPECT_EQ(Notify(0), AMDF_STATUS_OK);
  EXPECT_EQ(WaitForSingleObject(event_.payload.native_handle, 0),
            WAIT_OBJECT_0);
  EXPECT_EQ(state_.wait_count, 0u);
}

TEST_P(WindowsGpuKernelQueueTest, RepeatedNotificationsAreIndependentOfWait) {
  ASSERT_NO_FATAL_FAILURE(CreateNotificationEvent());
  ASSERT_EQ(Submit(1), AMDF_STATUS_OK);
  kmt_.wait_from_cpu =
      [](const D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMCPU* wait) -> NTSTATUS {
    ++current_state->wait_count;
    EXPECT_EQ(wait->ObjectHandleArray[0], 0x20u);
    EXPECT_EQ(wait->FenceValueArray[0], 1u);
    current_state->deferred_wait_event = wait->hAsyncEvent;
    return STATUS_SUCCESS;
  };
  EXPECT_EQ(Notify(1), AMDF_STATUS_OK);
  EXPECT_EQ(Notify(1), AMDF_STATUS_OK);
  EXPECT_EQ(state_.wait_count, 2u);
  EXPECT_EQ(state_.deferred_wait_event, event_.payload.native_handle);
  EXPECT_EQ(state_.progress, 0u);
  EXPECT_EQ(WaitForSingleObject(event_.payload.native_handle, 0), WAIT_TIMEOUT);

  kmt_.wait_from_cpu =
      [](const D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMCPU* wait) -> NTSTATUS {
    EXPECT_NE(wait->hAsyncEvent, current_state->deferred_wait_event);
    return FakeWaitFromCpu(wait);
  };
  amdf_wait_deadline_t deadline;
  ASSERT_EQ(amdf_wait_deadline_initialize(AMDF_TIMEOUT_INFINITE, 0, &deadline),
            AMDF_STATUS_OK);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_wait(queue_, 1, &deadline),
            AMDF_STATUS_OK);
  EXPECT_EQ(state_.wait_count, 3u);
  // The synchronous wait neither consumes nor cancels the caller's two hints.
  EXPECT_TRUE(SetEvent(state_.deferred_wait_event));
  EXPECT_TRUE(SetEvent(state_.deferred_wait_event));
  EXPECT_EQ(WaitForSingleObject(event_.payload.native_handle, 0),
            WAIT_OBJECT_0);
  EXPECT_EQ(WaitForSingleObject(event_.payload.native_handle, 0), WAIT_TIMEOUT);
}

TEST_P(WindowsGpuKernelQueueTest, NotificationFailurePreservesNativeStatus) {
  ASSERT_NO_FATAL_FAILURE(CreateNotificationEvent());
  ASSERT_EQ(Submit(1), AMDF_STATUS_OK);
  state_.wait_status = STATUS_NO_MEMORY;
  EXPECT_EQ(Notify(1), amdf_kmt_make_status(STATUS_NO_MEMORY));
  EXPECT_EQ(state_.progress, 0u);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_terminal_status(queue_),
            AMDF_STATUS_OK);
  EXPECT_EQ(WaitForSingleObject(event_.payload.native_handle, 0), WAIT_TIMEOUT);
  state_.wait_status = STATUS_SUCCESS;
  EXPECT_EQ(Notify(1), AMDF_STATUS_OK);
  EXPECT_EQ(WaitForSingleObject(event_.payload.native_handle, 0),
            WAIT_OBJECT_0);
  EXPECT_EQ(state_.submitted_values, (std::vector<uint64_t>{1}));
  EXPECT_EQ(state_.diagnostic_count, 1u);
}

TEST_P(WindowsGpuKernelQueueTest, FatalNotificationFailureIsNotCompletion) {
  ASSERT_NO_FATAL_FAILURE(CreateNotificationEvent());
  ASSERT_EQ(Submit(1), AMDF_STATUS_OK);
  state_.wait_status = STATUS_DEVICE_REMOVED;
  const auto lost = amdf_kmt_make_status(STATUS_DEVICE_REMOVED);
  EXPECT_EQ(Notify(1), lost);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_terminal_status(queue_), lost);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_progress(queue_), 0u);
  EXPECT_EQ(Notify(1), lost);
  EXPECT_EQ(state_.wait_count, 1u);
  EXPECT_EQ(WaitForSingleObject(event_.payload.native_handle, 0), WAIT_TIMEOUT);
}

TEST_P(WindowsGpuKernelQueueTest, ResetWakeRequiresIndependentStatusCheck) {
  ASSERT_NO_FATAL_FAILURE(CreateNotificationEvent());
  ASSERT_EQ(Submit(1), AMDF_STATUS_OK);
  state_.progress_on_wait_success = UINT64_MAX;
  EXPECT_EQ(Notify(1), AMDF_STATUS_OK);
  EXPECT_EQ(WaitForSingleObject(event_.payload.native_handle, 0),
            WAIT_OBJECT_0);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_progress(queue_), 0u);
  const auto lost = amdf_make_api_status(AMDF_STATUS_CODE_DEVICE_LOST);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_terminal_status(queue_), lost);
  EXPECT_EQ(Notify(1), lost);
  EXPECT_EQ(state_.wait_count, 1u);
  EXPECT_EQ(WaitForSingleObject(event_.payload.native_handle, 0), WAIT_TIMEOUT);
}

TEST_P(WindowsGpuKernelQueueTest,
       MappingWaitUsesTheSameProgressWithoutCpuWait) {
  D3DDDI_UPDATEGPUVIRTUALADDRESS_OPERATION operation = {};
  operation.OperationType = D3DDDI_UPDATEGPUVIRTUALADDRESS_UNMAP;
  bool mutated = false;
  bool accepted = false;
  EXPECT_EQ(amdf_gpu_wddm_kernel_queue_update_memory(queue_, 1, &operation, 19,
                                                     &mutated, &accepted),
            AMDF_STATUS_OK);
  EXPECT_TRUE(mutated);
  EXPECT_TRUE(accepted);
  EXPECT_EQ(state_.mapping_predecessor, 18u);
  EXPECT_EQ(state_.ordering_point, 19u);
  EXPECT_EQ(state_.wait_count, 0u);
  EXPECT_EQ(state_.progress, 0u);
}

TEST_P(WindowsGpuKernelQueueTest,
       RejectedMappingDoesNotEnqueueAnUnresolvableWait) {
  state_.mapping_status = STATUS_NO_MEMORY;
  D3DDDI_UPDATEGPUVIRTUALADDRESS_OPERATION operation = {};
  bool mutated = false;
  bool accepted = false;
  EXPECT_EQ(amdf_gpu_wddm_kernel_queue_update_memory(queue_, 1, &operation, 19,
                                                     &mutated, &accepted),
            amdf_kmt_make_status(STATUS_NO_MEMORY));
  EXPECT_TRUE(mutated);
  EXPECT_FALSE(accepted);
  EXPECT_EQ(state_.ordering_point, 0u);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_terminal_status(queue_),
            AMDF_STATUS_OK);
}

TEST_P(WindowsGpuKernelQueueTest,
       FailedDependencyPreservesAcceptanceAndFailsQueue) {
  state_.ordering_status = STATUS_NO_MEMORY;
  D3DDDI_UPDATEGPUVIRTUALADDRESS_OPERATION operation = {};
  bool mutated = false;
  bool accepted = false;
  const auto failure = amdf_kmt_make_status(STATUS_NO_MEMORY);
  EXPECT_EQ(amdf_gpu_wddm_kernel_queue_update_memory(queue_, 1, &operation, 19,
                                                     &mutated, &accepted),
            failure);
  EXPECT_TRUE(mutated);
  EXPECT_TRUE(accepted);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_terminal_status(queue_), failure);
  EXPECT_EQ(Submit(20), failure);
  EXPECT_TRUE(state_.submitted_values.empty());
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_progress(queue_), 0u);
  state_.progress = 19;
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_progress(queue_), 19u);
}

TEST_P(WindowsGpuKernelQueueTest, BridgeFailureConsumesProviderOwner) {
  state_.destroy_status = STATUS_DEVICE_BUSY;
  ASSERT_EQ(state_.live_allocation_count, 1u);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_destroy(queue_),
            amdf_kmt_make_status(STATUS_DEVICE_BUSY));
  queue_ = nullptr;
  EXPECT_EQ(state_.destroy_count, 1u);
  EXPECT_EQ(state_.live_allocation_count, 0u);
}

TEST_P(WindowsGpuKernelQueueTest,
       PublishesSeveralPointsBeforeWaitingForPrefix) {
  ASSERT_EQ(Submit(1), AMDF_STATUS_OK);
  ASSERT_EQ(Submit(2), AMDF_STATUS_OK);
  ASSERT_EQ(Submit(3), AMDF_STATUS_OK);
  EXPECT_EQ(state_.submitted_values, (std::vector<uint64_t>{1, 2, 3}));
  EXPECT_EQ(state_.progress, 0u);
  EXPECT_EQ(state_.wait_count, 0u);
  amdf_wait_deadline_t deadline;
  ASSERT_EQ(amdf_wait_deadline_initialize(AMDF_TIMEOUT_INFINITE, 0, &deadline),
            AMDF_STATUS_OK);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_wait(queue_, 3, &deadline),
            AMDF_STATUS_OK);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_progress(queue_), 3u);
  EXPECT_EQ(state_.wait_count, 1u);
}

TEST_P(WindowsGpuKernelQueueTest, RejectedCompletionPointCanBeSubmittedAgain) {
  constexpr uint64_t submission = 1;
  state_.submit_status = STATUS_NO_MEMORY;
  EXPECT_EQ(Submit(submission), amdf_kmt_make_status(STATUS_NO_MEMORY));
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_terminal_status(queue_),
            AMDF_STATUS_OK);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_progress(queue_), 0u);
  EXPECT_EQ(state_.diagnostic_count, 1u);

  state_.submit_status = STATUS_SUCCESS;
  EXPECT_EQ(Submit(submission), AMDF_STATUS_OK);
  EXPECT_EQ(state_.submitted_values, (std::vector<uint64_t>{1, 1}));
  amdf_wait_deadline_t deadline;
  ASSERT_EQ(amdf_wait_deadline_initialize(AMDF_TIMEOUT_INFINITE, 0, &deadline),
            AMDF_STATUS_OK);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_wait(queue_, submission, &deadline),
            AMDF_STATUS_OK);
  EXPECT_EQ(state_.diagnostic_count, 1u);
}

TEST_P(WindowsGpuKernelQueueTest, FatalRejectionStopsAllQueuesOnDevice) {
  amdf_gpu_umd_kernel_queue_t* sibling = nullptr;
  ASSERT_EQ(amdf_gpu_umd_kernel_queue_create(&device_, GetParam(), &sibling),
            AMDF_STATUS_OK);
  state_.submit_status = STATUS_DEVICE_REMOVED;
  constexpr uint64_t submission = 1;
  const amdf_status_t lost = amdf_kmt_make_status(STATUS_DEVICE_REMOVED);
  EXPECT_EQ(Submit(submission), lost);
  state_.submit_status = STATUS_SUCCESS;
  EXPECT_EQ(Submit(submission), lost);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_submit(sibling, 0x20000, 64, submission),
            lost);
  EXPECT_EQ(state_.submitted_values.size(), 1u);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_terminal_status(sibling), lost);
  EXPECT_EQ(state_.diagnostic_count, 0u);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_destroy(sibling), AMDF_STATUS_OK);
}

TEST_P(WindowsGpuKernelQueueTest,
       FailedSignalPreservesAcceptanceAndStopsPublication) {
  state_.signal_status = STATUS_NO_MEMORY;
  const auto failure = amdf_kmt_make_status(STATUS_NO_MEMORY);
  EXPECT_EQ(Submit(1), AMDF_STATUS_OK);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_terminal_status(queue_), failure);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_progress(queue_), 0u);
  EXPECT_EQ(Submit(1), failure);
  EXPECT_EQ(Submit(2), failure);
  EXPECT_EQ(state_.submitted_values, (std::vector<uint64_t>{1}));
  CreateNotificationEvent();
  EXPECT_EQ(Notify(1), failure);
  EXPECT_EQ(state_.wait_count, 0u);
  EXPECT_EQ(state_.allocation_count, 1u);
  // Only independently supplied native progress proves final access. Cached
  // failure remains visible after that point; it is never treated as success.
  state_.progress = 1;
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_progress(queue_), 1u);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_terminal_status(queue_), failure);
}

TEST_P(WindowsGpuKernelQueueTest, SoftwareContextOmitsHardwareMappingOrdering) {
  EXPECT_GT(amdf_gpu_umd_kernel_queue_mapping_capacity(queue_), 0u);
  auto create = provider_.gpu_kernel_queue_create;
  provider_.gpu_kernel_queue_create =
      [](amdf_dxg_provider_gpu_adapter_t* adapter,
         const amdf_dxg_provider_gpu_kernel_queue_create_info_t* create_info,
         amdf_dxg_provider_gpu_kernel_queue_t** out_queue,
         amdf_dxg_provider_gpu_kernel_queue_info_t* out_info,
         uint32_t* out_native_status) {
        const auto result = FakeCreateQueue(adapter, create_info, out_queue,
                                            out_info, out_native_status);
        out_info->queue_handle = 0;
        return result;
      };
  amdf_gpu_umd_kernel_queue_t* software_queue = nullptr;
  ASSERT_EQ(
      amdf_gpu_umd_kernel_queue_create(&device_, GetParam(), &software_queue),
      AMDF_STATUS_OK);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_mapping_capacity(software_queue), 0u);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_destroy(software_queue), AMDF_STATUS_OK);
  provider_.gpu_kernel_queue_create = create;
}

TEST_P(WindowsGpuKernelQueueTest, RecoverableWaitErrorDoesNotReplayCommand) {
  constexpr uint64_t submission = 1;
  ASSERT_EQ(Submit(submission), AMDF_STATUS_OK);
  state_.wait_status = STATUS_NO_MEMORY;
  amdf_wait_deadline_t deadline;
  ASSERT_EQ(amdf_wait_deadline_initialize(AMDF_TIMEOUT_INFINITE, 0, &deadline),
            AMDF_STATUS_OK);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_wait(queue_, submission, &deadline),
            amdf_kmt_make_status(STATUS_NO_MEMORY));
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_terminal_status(queue_),
            AMDF_STATUS_OK);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_progress(queue_), 0u);
  state_.wait_status = STATUS_SUCCESS;
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_wait(queue_, submission, &deadline),
            AMDF_STATUS_OK);
  EXPECT_EQ(state_.submitted_values.size(), 1u);
  EXPECT_EQ(state_.wait_count, 2u);
}

TEST_P(WindowsGpuKernelQueueTest,
       NativeWaitFailureIsNotHiddenByConcurrentProgress) {
  constexpr uint64_t submission = 1;
  ASSERT_EQ(Submit(submission), AMDF_STATUS_OK);
  state_.wait_status = STATUS_DEVICE_REMOVED;
  state_.progress_on_wait_error = submission;
  amdf_wait_deadline_t deadline;
  ASSERT_EQ(amdf_wait_deadline_initialize(AMDF_TIMEOUT_INFINITE, 0, &deadline),
            AMDF_STATUS_OK);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_wait(queue_, submission, &deadline),
            amdf_kmt_make_status(STATUS_DEVICE_REMOVED));
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_progress(queue_), submission);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_terminal_status(queue_),
            amdf_kmt_make_status(STATUS_DEVICE_REMOVED));
}

TEST_P(WindowsGpuKernelQueueTest, TimeoutDoesNotRetireOrFailAcceptedWork) {
  constexpr uint64_t submission = 1;
  ASSERT_EQ(Submit(submission), AMDF_STATUS_OK);
  amdf_wait_deadline_t deadline;
  ASSERT_EQ(amdf_wait_deadline_initialize(0, 0, &deadline), AMDF_STATUS_OK);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_wait(queue_, submission, &deadline),
            amdf_make_api_status(AMDF_STATUS_CODE_DEADLINE_EXCEEDED));
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_progress(queue_), 0u);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_terminal_status(queue_),
            AMDF_STATUS_OK);
  EXPECT_EQ(state_.wait_count, 0u);
  EXPECT_EQ(state_.diagnostic_count, 0u);
  ASSERT_EQ(amdf_wait_deadline_initialize(AMDF_TIMEOUT_INFINITE, 0, &deadline),
            AMDF_STATUS_OK);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_wait(queue_, submission, &deadline),
            AMDF_STATUS_OK);
}

TEST_P(WindowsGpuKernelQueueTest,
       EarlierWaitCanProgressAfterLaterWaitTimesOut) {
  ASSERT_EQ(Submit(1), AMDF_STATUS_OK);
  ASSERT_EQ(Submit(2), AMDF_STATUS_OK);
  ASSERT_EQ(Submit(3), AMDF_STATUS_OK);
  kmt_.wait_from_cpu =
      [](const D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMCPU* wait) -> NTSTATUS {
    ++current_state->wait_count;
    EXPECT_EQ(wait->FenceValueArray[0], 2u);
    current_state->deferred_wait_event = wait->hAsyncEvent;
    return STATUS_SUCCESS;
  };
  const auto timed_out =
      amdf_make_api_status(AMDF_STATUS_CODE_DEADLINE_EXCEEDED);
  // These finite waits exercise timeout retention. The native dependency
  // deliberately leaves point 2 incomplete until after point 1 is observed.
  constexpr uint64_t timeout = UINT64_C(100000000);
  amdf_wait_deadline_t deadline;
  ASSERT_EQ(amdf_wait_deadline_initialize(timeout, 0, &deadline),
            AMDF_STATUS_OK);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_wait(queue_, 2, &deadline), timed_out);
  ASSERT_NE(state_.deferred_wait_event, nullptr);
  EXPECT_EQ(state_.wait_count, 1u);
  EXPECT_EQ(state_.progress, 0u);

  // Repeating the same timed-out wait reuses its accepted registration.
  ASSERT_EQ(amdf_wait_deadline_initialize(timeout, 0, &deadline),
            AMDF_STATUS_OK);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_wait(queue_, 2, &deadline), timed_out);
  EXPECT_EQ(state_.wait_count, 1u);

  // An earlier request needs its own notification. Native failure must be
  // returned without discarding the accepted later request or either command.
  kmt_.wait_from_cpu = FakeWaitFromCpu;
  state_.wait_status = STATUS_NO_MEMORY;
  ASSERT_EQ(amdf_wait_deadline_initialize(timeout, 0, &deadline),
            AMDF_STATUS_OK);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_wait(queue_, 1, &deadline),
            amdf_kmt_make_status(STATUS_NO_MEMORY));
  EXPECT_EQ(state_.wait_count, 2u);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_terminal_status(queue_),
            AMDF_STATUS_OK);
  state_.wait_status = STATUS_SUCCESS;
  ASSERT_EQ(amdf_wait_deadline_initialize(timeout, 0, &deadline),
            AMDF_STATUS_OK);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_wait(queue_, 1, &deadline),
            AMDF_STATUS_OK);
  EXPECT_EQ(state_.progress, 1u);
  EXPECT_EQ(state_.wait_count, 3u);

  // The original notification can still arrive. Reusing the event for point
  // 3 must observe its actual progress, not confuse the old wake with it.
  state_.progress = 2;
  EXPECT_TRUE(SetEvent(state_.deferred_wait_event));
  ASSERT_EQ(amdf_wait_deadline_initialize(AMDF_TIMEOUT_INFINITE, 0, &deadline),
            AMDF_STATUS_OK);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_wait(queue_, 3, &deadline),
            AMDF_STATUS_OK);
  EXPECT_EQ(state_.progress, 3u);
  EXPECT_EQ(state_.wait_count, 4u);
  EXPECT_EQ(state_.submitted_values, (std::vector<uint64_t>{1, 2, 3}));
}

TEST_P(WindowsGpuKernelQueueTest, ResetFenceDoesNotCompleteAcceptedWork) {
  constexpr uint64_t submission = 1;
  ASSERT_EQ(Submit(submission), AMDF_STATUS_OK);
  state_.progress = UINT64_MAX;
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_progress(queue_), 0u);
  const auto lost = amdf_make_api_status(AMDF_STATUS_CODE_DEVICE_LOST);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_terminal_status(queue_), lost);
  amdf_wait_deadline_t deadline;
  ASSERT_EQ(amdf_wait_deadline_initialize(AMDF_TIMEOUT_INFINITE, 0, &deadline),
            AMDF_STATUS_OK);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_wait(queue_, submission, &deadline),
            lost);
  EXPECT_EQ(Submit(submission + 1), lost);
  EXPECT_EQ(state_.submitted_values.size(), 1u);
  EXPECT_EQ(state_.wait_count, 0u);
  EXPECT_EQ(state_.diagnostic_count, 1u);
}

TEST_P(WindowsGpuKernelQueueTest, ResetDuringWaitDoesNotCompleteAcceptedWork) {
  constexpr uint64_t submission = 1;
  ASSERT_EQ(Submit(submission), AMDF_STATUS_OK);
  state_.progress_on_wait_success = UINT64_MAX;
  amdf_wait_deadline_t deadline;
  ASSERT_EQ(amdf_wait_deadline_initialize(AMDF_TIMEOUT_INFINITE, 0, &deadline),
            AMDF_STATUS_OK);
  const auto lost = amdf_make_api_status(AMDF_STATUS_CODE_DEVICE_LOST);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_wait(queue_, submission, &deadline),
            lost);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_progress(queue_), 0u);
  EXPECT_EQ(amdf_gpu_umd_kernel_queue_query_terminal_status(queue_), lost);
  EXPECT_EQ(state_.submitted_values.size(), 1u);
  EXPECT_EQ(state_.wait_count, 1u);
  EXPECT_EQ(state_.diagnostic_count, 1u);
}

INSTANTIATE_TEST_SUITE_P(CommandFormats, WindowsGpuKernelQueueTest,
                         ::testing::Values(AMDF_QUEUE_COMMAND_TYPE_GPU_PM4,
                                           AMDF_QUEUE_COMMAND_TYPE_GPU_SDMA));

}  // namespace
