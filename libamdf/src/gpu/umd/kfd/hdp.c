// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#define _GNU_SOURCE
#include "libamdf/src/gpu/umd/kfd/hdp.h"

#include <drm/amdgpu_drm.h>
#include <linux/kfd_ioctl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>

#include "libamdf/src/allocator.h"
#include "libamdf/src/gpu/umd/kfd/buffer.h"
#include "libamdf/src/gpu/umd/kfd/topology.h"
#include "libamdf/src/platform/linux/file.h"

// One device-owned mapping of KFD's remapped HDP register page.
struct amdf_gpu_kfd_hdp_t {
  // Device borrowed through terminal release.
  amdf_gpu_umd_device_t* device;
  // Owned CPU VA reservation, replaced in place by the uncached KFD mapping.
  void* mapping;
  // Native special-allocation identity, or zero before allocation succeeds.
  uint64_t handle;
  // Completed GPU map prefix, including a pending final synchronization.
  uint32_t mapped_count;
};

// Physical GC9 reads the RLC clock. GC11 and GC12.0 read SMUIO. A
// successful ioctl can still return zero without touching the GPU when
// the clock callback is absent. Inaccessible MMIO can read as all ones.
static amdf_status_t amdf_gpu_kfd_hdp_posting_read(int render_descriptor) {
  uint64_t timestamp = 0;
  struct drm_amdgpu_info query = {
      .return_pointer = (uintptr_t)&timestamp,
      .return_size = sizeof(timestamp),
      .query = AMDGPU_INFO_TIMESTAMP,
  };
  int result;
  do {
    result = ioctl(render_descriptor, DRM_IOCTL_AMDGPU_INFO, &query);
  } while (result == -1 && errno == EINTR);
  if (result != 0) {
    return amdf_linux_error(errno);
  }
  if (timestamp == 0) {
    return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
  return timestamp == UINT64_MAX ? amdf_linux_error(EIO) : AMDF_STATUS_OK;
}

static int amdf_gpu_kfd_hdp_map_ioctl(amdf_gpu_umd_device_t* device,
                                      amdf_gpu_kfd_memory_priority_t priority,
                                      unsigned long request, void* arguments) {
  amdf_gpu_kfd_device_lock_memory(device, priority);
  int result;
  do {
    result = ioctl(device->descriptor, request, arguments);
  } while (result == -1 && errno == EINTR);
  const int error = errno;
  amdf_gpu_kfd_device_unlock_memory(device);
  errno = error;
  return result;
}

static amdf_status_t amdf_gpu_kfd_hdp_release_native(amdf_gpu_kfd_hdp_t* hdp) {
  if (hdp->mapped_count != 0) {
    uint32_t gpu_id = hdp->device->topology.gpu_id;
    struct kfd_ioctl_unmap_memory_from_gpu_args unmap = {
        .handle = hdp->handle,
        .device_ids_array_ptr = (uintptr_t)&gpu_id,
        .n_devices = hdp->mapped_count,
    };
    if (amdf_gpu_kfd_hdp_map_ioctl(
            hdp->device, AMDF_GPU_KFD_MEMORY_PRIORITY_RELEASE,
            AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap) != 0) {
      return amdf_linux_error(errno);
    }
    if (unmap.n_success != hdp->mapped_count) {
      return amdf_linux_error(EPROTO);
    }
    hdp->mapped_count = 0;
  }
  if (hdp->mapping != NULL) {
    if (munmap(hdp->mapping, hdp->device->page_size) != 0) {
      return amdf_linux_error(errno);
    }
    hdp->mapping = NULL;
  }
  if (hdp->handle != 0) {
    struct kfd_ioctl_free_memory_of_gpu_args release = {
        .handle = hdp->handle,
    };
    amdf_gpu_kfd_device_lock_memory(hdp->device,
                                    AMDF_GPU_KFD_MEMORY_PRIORITY_RELEASE);
    const int result =
        ioctl(hdp->device->descriptor, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &release);
    const int error = errno;
    amdf_gpu_kfd_device_unlock_memory(hdp->device);
    if (result != 0) {
      return amdf_linux_error(error);
    }
    hdp->handle = 0;
  }
  return AMDF_STATUS_OK;
}

amdf_status_t amdf_gpu_kfd_hdp_destroy(amdf_gpu_kfd_hdp_t* hdp) {
  const amdf_status_t status = amdf_gpu_kfd_hdp_release_native(hdp);
  amdf_free(hdp->device->host_allocator, hdp);
  return status;
}

amdf_status_t amdf_gpu_kfd_hdp_create(amdf_gpu_umd_device_t* device,
                                      amdf_gpu_kfd_hdp_t** out_hdp) {
  if ((device->topology.memory_features &
       AMDF_GPU_DEVICE_FEATURE_HOST_VISIBLE_LOCAL_MEMORY) == 0 ||
      !amdf_gpu_kfd_topology_supports_hdp_remap(&device->topology,
                                                device->page_size)) {
    *out_hdp = NULL;
    return AMDF_STATUS_OK;
  }
  amdf_status_t status =
      amdf_gpu_kfd_hdp_posting_read(device->render_descriptor);
  if (status == amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED)) {
    *out_hdp = NULL;
    return AMDF_STATUS_OK;
  }
  if (!amdf_status_is_ok(status)) {
    return status;
  }

  amdf_gpu_kfd_hdp_t* hdp = NULL;
  status = amdf_calloc(device->host_allocator, sizeof(*hdp),
                       amdf_alignof(amdf_gpu_kfd_hdp_t), (void**)&hdp);
  if (!amdf_status_is_ok(status)) {
    return status;
  }
  hdp->device = device;
  void* mapping = mmap(NULL, device->page_size, PROT_NONE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (mapping == MAP_FAILED) {
    status = amdf_linux_error(errno);
  } else {
    hdp->mapping = mapping;
  }

  const uint64_t address = (uintptr_t)hdp->mapping;
  if (amdf_status_is_ok(status) &&
      (address < device->topology.virtual_address.begin ||
       address >= device->topology.virtual_address.end ||
       device->page_size > device->topology.virtual_address.end - address)) {
    status = amdf_make_api_status(AMDF_STATUS_CODE_OUT_OF_RANGE);
  }
  struct kfd_ioctl_alloc_memory_of_gpu_args allocate = {
      .va_addr = address,
      .size = device->page_size,
      .gpu_id = device->topology.gpu_id,
      .flags = KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP |
               AMDF_GPU_KFD_ALLOC_MEM_FLAGS_WRITABLE |
               KFD_IOC_ALLOC_MEM_FLAGS_COHERENT,
  };
  if (amdf_status_is_ok(status)) {
    status = amdf_gpu_kfd_buffer_allocate_native(device, &allocate);
    if (amdf_status_is_ok(status)) {
      hdp->handle = allocate.handle;
      if (hdp->handle == 0) {
        status = amdf_linux_error(EPROTO);
      }
    }
  }
  if (amdf_status_is_ok(status)) {
    mapping =
        mmap(hdp->mapping, device->page_size, PROT_WRITE,
             MAP_SHARED | MAP_FIXED, device->descriptor, allocate.mmap_offset);
    if (mapping == MAP_FAILED) {
      status = amdf_linux_error(errno);
    } else if (mapping != hdp->mapping) {
      status = amdf_linux_error(EPROTO);
    }
  }
  if (amdf_status_is_ok(status)) {
    uint32_t gpu_id = device->topology.gpu_id;
    struct kfd_ioctl_map_memory_to_gpu_args map = {
        .handle = hdp->handle,
        .device_ids_array_ptr = (uintptr_t)&gpu_id,
        .n_devices = 1,
    };
    const int result =
        amdf_gpu_kfd_hdp_map_ioctl(device, AMDF_GPU_KFD_MEMORY_PRIORITY_ACQUIRE,
                                   AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map);
    hdp->mapped_count = map.n_success;
    if (result != 0) {
      status = amdf_linux_error(errno);
    } else if (map.n_success != 1) {
      status = amdf_linux_error(EPROTO);
    }
  }
  if (amdf_status_is_ok(status)) {
    *out_hdp = hdp;
  } else {
    const amdf_status_t release_status = amdf_gpu_kfd_hdp_destroy(hdp);
    if (!amdf_status_is_ok(release_status)) {
      status = release_status;
    }
  }
  return status;
}

amdf_status_t amdf_gpu_kfd_hdp_publish_host_writes(amdf_gpu_kfd_hdp_t* hdp) {
  // Concurrent publishers each issue one aligned write. Linux documents
  // platform failures on reads of the remap. A live clock read on the same
  // device completes the posted write before the caller releases its work.
  volatile uint32_t* control =
      (volatile uint32_t*)((uint8_t*)hdp->mapping +
                           KFD_MMIO_REMAP_HDP_MEM_FLUSH_CNTL);
  __atomic_store_n(control, 1, __ATOMIC_RELAXED);
  const amdf_status_t status =
      amdf_gpu_kfd_hdp_posting_read(hdp->device->render_descriptor);
  // Losing an advertised release mechanism is an I/O failure.
  return status == amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED)
             ? amdf_linux_error(EIO)
             : status;
}
