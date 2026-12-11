// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/gpu/umd/wddm/provider/adapter_state.h"

#include <ntstatus.h>

#include <cassert>

amdf_dxg_provider_gpu_adapter_t::~amdf_dxg_provider_gpu_adapter_t() {
  assert(live_queue_count.load(std::memory_order_relaxed) == 0);
}

namespace amdf::wddm_provider {

bool IsUnsupportedAdapterQueryStatus(uint32_t status) noexcept {
  return status == static_cast<uint32_t>(STATUS_OBJECT_NAME_NOT_FOUND) ||
         status == static_cast<uint32_t>(STATUS_REVISION_MISMATCH) ||
         status == static_cast<uint32_t>(STATUS_NOT_SUPPORTED);
}

void QueryGpuComputePreemption(amdf_dxg_provider_gpu_adapter_t* adapter,
                               uint32_t adapter_handle) noexcept {
  D3DKMT_WDDM_1_2_CAPS capabilities = {};
  amdf_status_t status = amdf_kmt_query_adapter_info(
      adapter->kmt, static_cast<D3DKMT_HANDLE>(adapter_handle),
      KMTQAITYPE_WDDM_1_2_CAPS, &capabilities, sizeof(capabilities));
  if (!amdf_status_is_ok(status)) {
    const uint32_t code = amdf_status_code(status);
    if (amdf_status_domain(status) == AMDF_STATUS_DOMAIN_NTSTATUS &&
        IsUnsupportedAdapterQueryStatus(code)) {
      status = amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
    }
    adapter->compute_preemption_status = status;
    adapter->compute_preemption_granularity =
        AMDF_GPU_WDDM_COMPUTE_PREEMPTION_GRANULARITY_UNKNOWN;
    return;
  }

  switch (capabilities.PreemptionCaps.ComputePreemptionGranularity) {
    case D3DKMDT_COMPUTE_PREEMPTION_NONE:
      adapter->compute_preemption_granularity =
          AMDF_GPU_WDDM_COMPUTE_PREEMPTION_GRANULARITY_NONE;
      break;
    case D3DKMDT_COMPUTE_PREEMPTION_DMA_BUFFER_BOUNDARY:
      adapter->compute_preemption_granularity =
          AMDF_GPU_WDDM_COMPUTE_PREEMPTION_GRANULARITY_DMA_BUFFER;
      break;
    case D3DKMDT_COMPUTE_PREEMPTION_DISPATCH_BOUNDARY:
      adapter->compute_preemption_granularity =
          AMDF_GPU_WDDM_COMPUTE_PREEMPTION_GRANULARITY_DISPATCH;
      break;
    case D3DKMDT_COMPUTE_PREEMPTION_THREAD_GROUP_BOUNDARY:
      adapter->compute_preemption_granularity =
          AMDF_GPU_WDDM_COMPUTE_PREEMPTION_GRANULARITY_THREAD_GROUP;
      break;
    case D3DKMDT_COMPUTE_PREEMPTION_THREAD_BOUNDARY:
      adapter->compute_preemption_granularity =
          AMDF_GPU_WDDM_COMPUTE_PREEMPTION_GRANULARITY_THREAD;
      break;
    case D3DKMDT_COMPUTE_PREEMPTION_SHADER_BOUNDARY:
      adapter->compute_preemption_granularity =
          AMDF_GPU_WDDM_COMPUTE_PREEMPTION_GRANULARITY_SHADER;
      break;
    default:
      adapter->compute_preemption_status =
          amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
      adapter->compute_preemption_granularity =
          AMDF_GPU_WDDM_COMPUTE_PREEMPTION_GRANULARITY_UNKNOWN;
      return;
  }
  adapter->compute_preemption_status = AMDF_STATUS_OK;
}

const amdf_dxg_private_queue_profile_t* SelectGpuKernelQueueProfile(
    const amdf_dxg_provider_gpu_adapter_t* adapter,
    amdf_dxg_provider_gpu_queue_command_type_t command_type) noexcept {
  switch (command_type) {
    case AMDF_DXG_PROVIDER_GPU_QUEUE_COMMAND_TYPE_PM4:
      return &adapter->pm4_queue_profile;
    case AMDF_DXG_PROVIDER_GPU_QUEUE_COMMAND_TYPE_SDMA:
      return &adapter->sdma_queue_profile;
    default:
      return nullptr;
  }
}

amdf_dxg_provider_result_t PrepareGpuAdapterClose(
    amdf_dxg_provider_gpu_adapter_t* adapter,
    uint32_t* out_native_status) noexcept {
  if (adapter == nullptr || out_native_status == nullptr) {
    return AMDF_DXG_PROVIDER_RESULT_INVALID_ARGUMENT;
  }
  *out_native_status = 0;
  return adapter->live_queue_count.load(std::memory_order_acquire) == 0
             ? AMDF_DXG_PROVIDER_RESULT_SUCCESS
             : AMDF_DXG_PROVIDER_RESULT_BUSY;
}

}  // namespace amdf::wddm_provider
