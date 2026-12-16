// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/gpu/umd/endpoint_profile.h"

#include <stddef.h>

#include "libamdf/src/allocator.h"
#include "libamdf/src/gpu/umd/dxg/adapter.h"
#include "libamdf/src/gpu/umd/dxg/endpoint_properties.h"
#include "libamdf/src/gpu/umd/wddm/memory_profile.h"
#include "libamdf/src/gpu/umd/wddm/provider/api.h"
#include "libamdf/src/host_memory.h"
#include "libamdf/src/platform/windows/endpoint.h"
#include "libamdf/src/platform/windows/endpoint_properties.h"

amdf_status_t amdf_gpu_umd_create_endpoint_profile(
    amdf_platform_endpoint_t* platform_endpoint,
    amdf_allocator_t host_allocator,
    amdf_gpu_endpoint_profile_t** out_profile) {
  amdf_gpu_dxg_adapter_t adapter = {0};
  bool profile_available = false;
  amdf_gpu_endpoint_profile_t profile = {0};
  amdf_dxg_provider_gpu_properties_t provider_properties = {0};
  LUID adapter_luid;
  uint32_t physical_adapter_index = 0;
  amdf_windows_endpoint_id_decode(&platform_endpoint->id, &adapter_luid,
                                  &physical_adapter_index);
  amdf_gpu_wddm_provider_native_api_t provider_native_api = {
      .kmt = &platform_endpoint->instance->kmt,
      .d3d12 = &platform_endpoint->instance->d3d12,
  };
  const amdf_dxg_provider_gpu_adapter_open_info_t open_info = {
      .adapter_handle = (uint32_t)platform_endpoint->adapter,
      .physical_adapter_index = physical_adapter_index,
      .adapter_luid = ((uint64_t)(uint32_t)adapter_luid.HighPart << 32) |
                      adapter_luid.LowPart,
      .native_transport =
          {
              .context = &provider_native_api,
          },
  };
  amdf_status_t status = amdf_gpu_dxg_adapter_initialize(
      amdf_gpu_wddm_default_api(), &open_info, host_allocator, &adapter,
      &provider_properties);
  if (status == amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED)) {
    status = AMDF_STATUS_OK;
  }

  if (amdf_status_is_ok(status) && adapter.native != NULL) {
    amdf_gpu_endpoint_properties_t properties = {0};
    if (amdf_gpu_dxg_endpoint_properties_translate(&provider_properties,
                                                   &properties)) {
      const amdf_kmt_api_t* kmt = &platform_endpoint->instance->kmt;
      for (uint32_t i = 0; i < properties.queue_family_count; ++i) {
        amdf_gpu_queue_family_properties_t* family =
            &properties.queue_families[i];
        if ((family->kernel_queue_capabilities &
             AMDF_KERNEL_QUEUE_CAPABILITY_VIRTUAL_MEMORY) != 0) {
          if (kmt->update_gpu_virtual_address != NULL &&
              kmt->wait_on_hardware_queue != NULL) {
            family->roles |= AMDF_QUEUE_ROLE_VIRTUAL_MEMORY;
          } else {
            family->kernel_queue_capabilities &=
                ~AMDF_KERNEL_QUEUE_CAPABILITY_VIRTUAL_MEMORY;
          }
        }
      }
      if (amdf_gpu_endpoint_profile_initialize(&properties, &profile)) {
        profile_available = true;
      } else {
        status = amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL);
      }
    } else {
      status = amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL);
    }
  }

  amdf_status_t release_status = AMDF_STATUS_OK;
  if (adapter.native != NULL) {
    release_status = amdf_gpu_dxg_adapter_deinitialize(&adapter);
  }
  if (!amdf_status_is_ok(release_status)) {
    status = release_status;
  }

  if (amdf_status_is_ok(status) && !profile_available) {
    status = amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
  amdf_gpu_endpoint_profile_t* owned_profile = NULL;
  if (amdf_status_is_ok(status)) {
    status = amdf_malloc(host_allocator, sizeof(profile),
                         amdf_alignof(amdf_gpu_endpoint_profile_t),
                         (void**)&owned_profile);
  }
  if (amdf_status_is_ok(status)) {
    *owned_profile = profile;
    *out_profile = owned_profile;
  }
  return status;
}

amdf_status_t amdf_gpu_umd_sample_memory_scope(
    const amdf_platform_endpoint_t* endpoint, amdf_memory_scope_flags_t flags,
    amdf_memory_scope_observation_t* out_observation) {
  amdf_memory_source_observation_t process = {0};
  amdf_status_t status = amdf_gpu_wddm_sample_memory_source(
      endpoint, AMDF_MEMORY_CLASS_LOCAL, &process);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  amdf_memory_scope_observation_t observation = {0};
  if ((flags & AMDF_MEMORY_SCOPE_FLAG_SYSTEM_BACKED) != 0) {
    status = amdf_host_memory_sample_observation(&observation);
  } else {
    status = amdf_gpu_wddm_query_local_capacity(
        endpoint, &observation.capacity_byte_length);
    observation.available_byte_length = observation.capacity_byte_length;
  }
  if (amdf_status_is_ok(status)) {
    amdf_gpu_dxg_memory_scope_apply_budget(&observation, &process,
                                           out_observation);
  }
  return status;
}
