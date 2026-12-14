// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/gpu/umd/device.h"

#include <stddef.h>
#include <stdio.h>

#include "libamdf/src/allocator.h"
#include "libamdf/src/gpu/umd/wddm/device.h"
#include "libamdf/src/gpu/umd/wddm/memory.h"
#include "libamdf/src/gpu/umd/wddm/memory_profile.h"
#include "libamdf/src/gpu/umd/wddm/provider/api.h"
#include "libamdf/src/platform/windows/endpoint.h"
#include "libamdf/src/platform/windows/endpoint_properties.h"

#if defined(AMDF_OBSERVE_NATIVE_STARTUP)
#define AMDF_TRACE_ACTIVATION(phase)                                   \
  fprintf(stderr, "DeviceActivation phase=%s offset_ms=%llu\n", phase, \
          GetTickCount64() - activation_start)
#else
#define AMDF_TRACE_ACTIVATION(phase) ((void)0)
#endif  // AMDF_OBSERVE_NATIVE_STARTUP

static amdf_status_t amdf_gpu_wddm_device_release_native(
    amdf_gpu_umd_device_t* device) {
  const amdf_gpu_dxg_memory_device_t memory =
      amdf_gpu_wddm_memory_device(device);
  const amdf_status_t mapping_status =
      amdf_gpu_dxg_mapping_context_deinitialize(&device->mapping_context,
                                                device->kmt, &memory);
  if (!amdf_status_is_ok(mapping_status)) {
    return mapping_status;
  }
  if (device->provider_adapter.native != NULL) {
    const amdf_status_t status =
        amdf_gpu_dxg_adapter_deinitialize(&device->provider_adapter);
    if (!amdf_status_is_ok(status)) {
      return status;
    }
  }
  if (device->paging_queue != 0) {
    D3DDDI_DESTROYPAGINGQUEUE destroy_paging_queue = {0};
    destroy_paging_queue.hPagingQueue = device->paging_queue;
    const amdf_status_t status = amdf_kmt_make_status(
        device->kmt->destroy_paging_queue(&destroy_paging_queue));
    if (!amdf_status_is_ok(status)) {
      return status;
    }
    device->paging_queue = 0;
    device->paging_sync_object = 0;
    device->paging_fence = NULL;
  }
  if (device->device != 0) {
    D3DKMT_DESTROYDEVICE destroy_device = {0};
    destroy_device.hDevice = device->device;
    const amdf_status_t status =
        amdf_kmt_make_status(device->kmt->destroy_device(&destroy_device));
    if (!amdf_status_is_ok(status)) {
      return status;
    }
    device->device = 0;
  }
  return AMDF_STATUS_OK;
}

amdf_status_t amdf_gpu_umd_device_create(
    amdf_gpu_umd_instance_t* instance, amdf_platform_endpoint_t* endpoint,
    amdf_allocator_t host_allocator, amdf_native_lifetime_t native_lifetime,
    amdf_gpu_umd_device_t** out_device,
    amdf_gpu_umd_device_result_t* out_result) {
#if defined(AMDF_OBSERVE_NATIVE_STARTUP)
  const ULONGLONG activation_start = GetTickCount64();
#endif  // AMDF_OBSERVE_NATIVE_STARTUP
  // Shared KMT state belongs to the platform instance. Execution objects are
  // explicitly reclaimable under either lifetime policy.
  (void)instance;
  (void)native_lifetime;
  if (!amdf_kmt_api_supports_paging_devices(&endpoint->instance->kmt)) {
    return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
  amdf_gpu_dxg_memory_capabilities_t memory_capabilities = {0};
  AMDF_TRACE_ACTIVATION("memory-capabilities");
  const amdf_status_t capabilities_status =
      amdf_gpu_wddm_query_memory_capabilities(endpoint, &memory_capabilities);
  if (!amdf_status_is_ok(capabilities_status)) {
    return capabilities_status;
  }

  amdf_gpu_umd_device_t* device = NULL;
  amdf_status_t status =
      amdf_calloc(host_allocator, sizeof(*device),
                  amdf_alignof(amdf_gpu_umd_device_t), (void**)&device);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  device->host_allocator = host_allocator;
  InitializeSRWLock(&device->mapping_lock);
  amdf_kmt_device_status_initialize(&device->status);
  device->kmt = &endpoint->instance->kmt;
  device->adapter = endpoint->adapter;
  LUID adapter_luid;
  uint32_t physical_adapter_index;
  amdf_windows_endpoint_id_decode(&endpoint->id, &adapter_luid,
                                  &physical_adapter_index);
  device->adapter_luid =
      ((uint64_t)(uint32_t)adapter_luid.HighPart << 32) | adapter_luid.LowPart;
  device->physical_adapter_index = endpoint->physical_adapter_index;
  device->memory_capabilities = memory_capabilities;

  amdf_gpu_wddm_provider_native_api_t provider_native_api = {
      .kmt = &endpoint->instance->kmt,
      .d3d12 = &endpoint->instance->d3d12,
  };
  const amdf_dxg_provider_gpu_adapter_open_info_t open_info = {
      .adapter_handle = (uint32_t)endpoint->adapter,
      .physical_adapter_index = endpoint->physical_adapter_index,
      .adapter_luid = device->adapter_luid,
      .native_transport =
          {
              .context = &provider_native_api,
          },
  };
  AMDF_TRACE_ACTIVATION("adapter-initialize");
  status = amdf_gpu_dxg_adapter_initialize(
      amdf_gpu_wddm_default_api(), &open_info, host_allocator,
      &device->provider_adapter, &device->properties);
  if (amdf_status_is_ok(status)) {
    device->memory_capabilities.program_gfx_major =
        (uint32_t)device->properties.gfx_ip_major;
    device->memory_capabilities.program_host_is_fabric =
        !device->properties.is_discrete;
    device->memory_capabilities.program_host_rmw_supported =
        !device->properties.is_discrete ||
        device->properties.platform_atomic_support;
  }

  D3DKMT_CREATEDEVICE create_device = {0};
  create_device.hAdapter = endpoint->adapter;
  if (amdf_status_is_ok(status)) {
    AMDF_TRACE_ACTIVATION("CreateDevice");
    status = amdf_kmt_make_status(device->kmt->create_device(&create_device));
    AMDF_TRACE_ACTIVATION("CreateDevice-return");
  }
  if (amdf_status_is_ok(status)) {
    device->device = create_device.hDevice;
    if (device->device == 0) {
      status = amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL);
    }
  }

  D3DKMT_CREATEPAGINGQUEUE create_paging_queue = {0};
  if (amdf_status_is_ok(status)) {
    create_paging_queue.hDevice = device->device;
    create_paging_queue.Priority = D3DDDI_PAGINGQUEUE_PRIORITY_NORMAL;
    create_paging_queue.PhysicalAdapterIndex = endpoint->physical_adapter_index;
    AMDF_TRACE_ACTIVATION("CreatePagingQueue");
    status = amdf_kmt_make_status(
        device->kmt->create_paging_queue(&create_paging_queue));
    AMDF_TRACE_ACTIVATION("CreatePagingQueue-return");
  }
  if (amdf_status_is_ok(status)) {
    device->paging_queue = create_paging_queue.hPagingQueue;
    device->paging_sync_object = create_paging_queue.hSyncObject;
    device->paging_fence = (const volatile uint64_t*)
                               create_paging_queue.FenceValueCPUVirtualAddress;
    if (device->paging_queue == 0 || device->paging_sync_object == 0 ||
        device->paging_fence == NULL) {
      status = amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL);
    }
  }

  amdf_gpu_umd_device_result_t result = {0};
  if (amdf_status_is_ok(status)) {
    result.memory.flags = (device->properties.is_discrete
                               ? 0
                               : AMDF_MEMORY_SCOPE_FLAG_SYSTEM_BACKED) |
                          (device->kmt->query_video_memory_info
                               ? AMDF_MEMORY_SCOPE_FLAG_AVAILABLE_BYTES
                               : 0);
    if (device->properties.is_discrete) {
      D3DKMT_SEGMENTGROUPSIZEINFO sizes = {
          .PhysicalAdapterIndex = endpoint->physical_adapter_index,
      };
      status = amdf_kmt_query_adapter_info(device->kmt, endpoint->adapter,
                                           KMTQAITYPE_GETSEGMENTGROUPSIZE,
                                           &sizes, sizeof(sizes));
      result.memory.capacity_byte_length = sizes.LocalMemory;
    }
  }
  if (amdf_status_is_ok(status)) {
    result.id.words[0] = endpoint->id.words[0];
    result.id.words[1] =
        ((uint64_t)device->paging_queue << 32) | device->device;
    result.reset_epoch = 1;
    result.features = AMDF_GPU_DEVICE_FEATURE_DEVICE_RECREATION;
    if (amdf_kmt_api_supports_gpu_memory(device->kmt)) {
      result.features |= AMDF_GPU_DEVICE_FEATURE_HOST_REGISTRATION |
                         AMDF_GPU_DEVICE_FEATURE_LOCAL_MEMORY;
    }
    *out_result = result;
    *out_device = device;
  } else {
    const amdf_status_t release_status =
        amdf_gpu_wddm_device_release_native(device);
    if (!amdf_status_is_ok(release_status)) {
      status = release_status;
    }
    // Construction has submitted no work borrowing this host bookkeeping.
    amdf_free(host_allocator, device);
  }
  AMDF_TRACE_ACTIVATION("done");
  return status;
}

amdf_status_t amdf_gpu_umd_device_destroy(amdf_gpu_umd_device_t* device) {
  const amdf_status_t status = amdf_gpu_wddm_device_release_native(device);
  if (amdf_status_is_ok(status)) {
    const amdf_allocator_t host_allocator = device->host_allocator;
    amdf_free(host_allocator, device);
  }
  return status;
}
