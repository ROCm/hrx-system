// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/gpu/umd/kfd/memory_source.h"

#include <drm/amdgpu_drm.h>
#include <linux/kfd_ioctl.h>
#include <sys/ioctl.h>

#include "libamdf/src/gpu/umd/endpoint_profile.h"
#include "libamdf/src/gpu/umd/kfd/device.h"
#include "libamdf/src/platform/linux/endpoint.h"
#include "libamdf/src/platform/linux/file.h"

static amdf_status_t amdf_gpu_kfd_query_manager(
    int descriptor, bool local, struct drm_amdgpu_heap_info* out_heap) {
  struct drm_amdgpu_memory_info memory = {0};
  struct drm_amdgpu_info query = {
      .return_pointer = (uintptr_t)&memory,
      .return_size = sizeof(memory),
      .query = AMDGPU_INFO_MEMORY,
  };
  int result;
  do {
    result = ioctl(descriptor, DRM_IOCTL_AMDGPU_INFO, &query);
  } while (result < 0 && errno == EINTR);
  if (result < 0) {
    return amdf_linux_error(errno);
  }
  *out_heap = local ? memory.vram : memory.gtt;
  return AMDF_STATUS_OK;
}

amdf_status_t amdf_gpu_umd_sample_memory_scope(
    const amdf_platform_endpoint_t* endpoint, amdf_memory_scope_flags_t flags,
    amdf_memory_scope_observation_t* out_observation) {
  (void)flags;
  int descriptor = -1;
  amdf_status_t status = amdf_linux_endpoint_open_file(endpoint, &descriptor);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  struct drm_amdgpu_heap_info heap;
  status = amdf_gpu_kfd_query_manager(descriptor, true, &heap);
  const amdf_status_t close_status = amdf_linux_file_close(&descriptor);
  if (amdf_status_is_ok(status)) {
    status = close_status;
  }
  if (amdf_status_is_ok(status)) {
    const uint64_t capacity = heap.total_heap_size;
    // Pinned buffers can appear in both heap_usage and the reservations
    // excluded from usable_heap_size. These are overlapping bounds.
    const uint64_t unused =
        heap.heap_usage < capacity ? capacity - heap.heap_usage : 0;
    out_observation->capacity_byte_length = capacity;
    out_observation->available_byte_length =
        unused < heap.usable_heap_size ? unused : heap.usable_heap_size;
  }
  return status;
}

// AVAILABLE_MEMORY has no allocation-domain selector. It estimates VRAM on
// a device with a LOCAL route and system memory on a GTT-preferring client
// APU. A compute APU without real VRAM may instead report a partition bank.
static amdf_status_t amdf_gpu_kfd_sample_memory_source(
    const void* data, amdf_memory_class_t domain,
    amdf_memory_source_observation_t* out_observation) {
  const amdf_gpu_umd_device_t* device = data;
  const bool local = domain == AMDF_MEMORY_CLASS_LOCAL;
  struct drm_amdgpu_heap_info heap;
  const amdf_status_t status =
      amdf_gpu_kfd_query_manager(device->render_descriptor, local, &heap);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  const amdf_gpu_kfd_topology_t* topology = &device->topology;
  const bool client_gtt =
      topology->integrated && topology->vram.total_byte_length != 0 &&
      !(topology->memory_features & AMDF_GPU_DEVICE_FEATURE_LOCAL_MEMORY);
  if (local || client_gtt) {
    struct kfd_ioctl_get_available_memory_args query = {
        .gpu_id = topology->gpu_id,
    };
    int result;
    do {
      result = ioctl(device->descriptor, AMDKFD_IOC_AVAILABLE_MEMORY, &query);
    } while (result < 0 && errno == EINTR);
    if (result < 0) {
      return amdf_linux_error(errno);
    }
    out_observation->flags |=
        AMDF_MEMORY_SOURCE_OBSERVATION_FLAG_ALLOCATION_HEADROOM;
    out_observation->allocation_headroom_byte_length = query.available;
  }
  out_observation->flags |= AMDF_MEMORY_SOURCE_OBSERVATION_FLAG_MANAGER;
  if (!local) {
    out_observation->manager_limit_id = topology->gtt.id;
  }
  out_observation->manager_capacity_byte_length = heap.total_heap_size;
  out_observation->manager_usable_byte_length = heap.usable_heap_size;
  out_observation->manager_usage_byte_length = heap.heap_usage;
  return AMDF_STATUS_OK;
}

void amdf_gpu_kfd_memory_sources_initialize(amdf_gpu_umd_device_t* device) {
  device->system_memory_source = (amdf_memory_source_t){
      .sample_observation = amdf_gpu_kfd_sample_memory_source,
      .data = device,
      .domain = AMDF_MEMORY_CLASS_SYSTEM,
      .limit_count = 1,
      .limits = &device->topology.gtt,
  };
  device->local_memory_source = (amdf_memory_source_t){
      .sample_observation = amdf_gpu_kfd_sample_memory_source,
      .data = device,
      .domain = AMDF_MEMORY_CLASS_LOCAL,
  };
}
