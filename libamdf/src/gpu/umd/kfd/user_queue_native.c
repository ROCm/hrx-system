// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#define _GNU_SOURCE
#include "libamdf/src/gpu/umd/kfd/user_queue_native.h"

#include <errno.h>
#include <sys/ioctl.h>
#include <sys/mman.h>

#include "libamdf/src/gpu/umd/kfd/hdp.h"
#include "libamdf/src/platform/linux/file.h"

amdf_queue_family_placement_info_t amdf_gpu_kfd_user_queue_placement(
    const amdf_gpu_umd_device_t* device,
    amdf_queue_command_type_t command_type) {
  amdf_queue_family_placement_info_t placement = {
      .placement_capabilities = AMDF_QUEUE_PLACEMENT_CAPABILITY_HOST_LOCAL,
      .host_publication =
          {
              [AMDF_QUEUE_PLACEMENT_DEFAULT] =
                  AMDF_QUEUE_HOST_PUBLICATION_FLAG_KNOWN,
              [AMDF_QUEUE_PLACEMENT_HOST_LOCAL] =
                  AMDF_QUEUE_HOST_PUBLICATION_FLAG_KNOWN,
          },
  };
  if (device->topology.integrated || device->hdp != NULL) {
    placement.placement_capabilities |=
        AMDF_QUEUE_PLACEMENT_CAPABILITY_DEVICE_LOCAL;
    // AQL orders payload stores before a header in the same uncached ring.
    // A discrete PM4 or SDMA ring must reach the GPU before the host updates
    // its separately visible write index.
    amdf_queue_host_publication_flags_t publication =
        AMDF_QUEUE_HOST_PUBLICATION_FLAG_KNOWN;
    if (!device->topology.integrated &&
        command_type != AMDF_QUEUE_COMMAND_TYPE_GPU_AQL) {
      publication |= AMDF_QUEUE_HOST_PUBLICATION_FLAG_DEVICE_READ |
                     AMDF_QUEUE_HOST_PUBLICATION_FLAG_KERNEL_CALL;
    }
    placement.host_publication[AMDF_QUEUE_PLACEMENT_DEVICE_LOCAL] = publication;
  }
  return placement;
}

static amdf_status_t amdf_gpu_kfd_user_queue_buffer_create(
    void* user_data, amdf_gpu_umd_device_t* device,
    const amdf_gpu_kfd_buffer_create_info_t* create_info,
    amdf_gpu_kfd_buffer_t** out_buffer,
    amdf_gpu_kfd_buffer_result_t* out_result,
    amdf_memory_create_step_t* out_failed_step,
    amdf_status_t* out_rollback_status) {
  (void)user_data;
  return amdf_gpu_kfd_buffer_create(device, create_info, out_buffer, out_result,
                                    out_failed_step, out_rollback_status);
}

static amdf_status_t amdf_gpu_kfd_user_queue_buffer_destroy(
    void* user_data, amdf_gpu_kfd_buffer_t* buffer) {
  (void)user_data;
  return amdf_gpu_kfd_buffer_destroy(buffer);
}

static void amdf_gpu_kfd_user_queue_buffer_abandon(
    void* user_data, amdf_gpu_kfd_buffer_t* buffer) {
  (void)user_data;
  amdf_gpu_kfd_buffer_abandon(buffer);
}

static amdf_status_t amdf_gpu_kfd_user_queue_create_native(
    void* user_data, amdf_gpu_umd_device_t* device,
    struct kfd_ioctl_create_queue_args* inout_arguments) {
  (void)user_data;
  struct kfd_ioctl_create_queue_args arguments = *inout_arguments;
  amdf_gpu_kfd_device_lock_memory(device, AMDF_GPU_KFD_MEMORY_PRIORITY_ACQUIRE);
  const int result =
      ioctl(device->descriptor, AMDKFD_IOC_CREATE_QUEUE, &arguments);
  const int error = errno;
  amdf_gpu_kfd_device_unlock_memory(device);
  if (result != 0) {
    return amdf_linux_error(error);
  }
  *inout_arguments = arguments;
  return AMDF_STATUS_OK;
}

static amdf_status_t amdf_gpu_kfd_user_queue_destroy_native(
    void* user_data, amdf_gpu_umd_device_t* device, uint32_t queue_identifier) {
  (void)user_data;
  struct kfd_ioctl_destroy_queue_args arguments = {
      .queue_id = queue_identifier,
  };
  amdf_gpu_kfd_device_lock_memory(device, AMDF_GPU_KFD_MEMORY_PRIORITY_RELEASE);
  const int result =
      ioctl(device->descriptor, AMDKFD_IOC_DESTROY_QUEUE, &arguments);
  const int error = errno;
  amdf_gpu_kfd_device_unlock_memory(device);
  if (result == 0) {
    return AMDF_STATUS_OK;
  }
  return amdf_linux_error(error);
}

static amdf_status_t amdf_gpu_kfd_user_queue_enable_cooperative(
    void* user_data, amdf_gpu_umd_device_t* device, uint32_t queue_identifier) {
  (void)user_data;
  struct kfd_ioctl_alloc_queue_gws_args arguments = {
      .queue_id = queue_identifier,
      .num_gws = 1,
  };
  amdf_gpu_kfd_device_lock_memory(device, AMDF_GPU_KFD_MEMORY_PRIORITY_ACQUIRE);
  const int result =
      ioctl(device->descriptor, AMDKFD_IOC_ALLOC_QUEUE_GWS, &arguments);
  const int error = errno;
  amdf_gpu_kfd_device_unlock_memory(device);
  return result == 0 ? AMDF_STATUS_OK : amdf_linux_error(error);
}

static amdf_status_t amdf_gpu_kfd_user_queue_set_compute_unit_mask(
    void* user_data, amdf_gpu_umd_device_t* device, uint32_t queue_identifier,
    uint32_t bit_count, const uint32_t* mask) {
  (void)user_data;
  struct kfd_ioctl_set_cu_mask_args arguments = {
      .queue_id = queue_identifier,
      .num_cu_mask = bit_count,
      .cu_mask_ptr = (uintptr_t)mask,
  };
  amdf_gpu_kfd_device_lock_memory(device, AMDF_GPU_KFD_MEMORY_PRIORITY_ACQUIRE);
  const int result =
      ioctl(device->descriptor, AMDKFD_IOC_SET_CU_MASK, &arguments);
  const int error = errno;
  amdf_gpu_kfd_device_unlock_memory(device);
  return result == 0 ? AMDF_STATUS_OK : amdf_linux_error(error);
}

static amdf_status_t amdf_gpu_kfd_user_queue_update_native(
    void* user_data, amdf_gpu_umd_device_t* device,
    const struct kfd_ioctl_update_queue_args* arguments) {
  (void)user_data;
  struct kfd_ioctl_update_queue_args update = *arguments;
  amdf_gpu_kfd_device_lock_memory(device, AMDF_GPU_KFD_MEMORY_PRIORITY_RELEASE);
  const int result =
      ioctl(device->descriptor, AMDKFD_IOC_UPDATE_QUEUE, &update);
  const int error = errno;
  amdf_gpu_kfd_device_unlock_memory(device);
  return result == 0 ? AMDF_STATUS_OK : amdf_linux_error(error);
}

static amdf_status_t amdf_gpu_kfd_user_queue_doorbell_map(
    void* user_data, amdf_gpu_umd_device_t* device, uint64_t native_byte_offset,
    size_t byte_length, void** out_mapping) {
  (void)user_data;
  void* mapping = mmap(NULL, byte_length, PROT_READ | PROT_WRITE, MAP_SHARED,
                       device->descriptor, (off_t)native_byte_offset);
  if (mapping == MAP_FAILED) {
    return amdf_linux_error(errno);
  }
  *out_mapping = mapping;
  return AMDF_STATUS_OK;
}

static amdf_status_t amdf_gpu_kfd_user_queue_doorbell_unmap(
    void* user_data, void* mapping, size_t byte_length) {
  (void)user_data;
  return munmap(mapping, byte_length) == 0 ? AMDF_STATUS_OK
                                           : amdf_linux_error(errno);
}

static amdf_status_t amdf_gpu_kfd_user_queue_vm_fault_query(
    void* user_data, amdf_gpu_umd_device_t* device,
    struct drm_amdgpu_info_gpuvm_fault* out_fault) {
  (void)user_data;
  struct drm_amdgpu_info_gpuvm_fault fault = {0};
  struct drm_amdgpu_info query = {
      .return_pointer = (uintptr_t)&fault,
      .return_size = sizeof(fault),
      .query = AMDGPU_INFO_GPUVM_FAULT,
  };
  if (ioctl(device->render_descriptor, DRM_IOCTL_AMDGPU_INFO, &query) != 0) {
    return amdf_linux_error(errno);
  }
  *out_fault = fault;
  return AMDF_STATUS_OK;
}

static amdf_status_t amdf_gpu_kfd_user_queue_device_doorbell_create(
    void* user_data, amdf_gpu_umd_device_t* device, size_t byte_length,
    amdf_gpu_kfd_doorbell_t** out_doorbell, uint64_t* out_device_address,
    amdf_memory_create_step_t* out_failed_step,
    amdf_status_t* out_rollback_status) {
  (void)user_data;
  return amdf_gpu_kfd_doorbell_create(device, byte_length, out_doorbell,
                                      out_device_address, out_failed_step,
                                      out_rollback_status);
}

static amdf_status_t amdf_gpu_kfd_user_queue_device_doorbell_destroy(
    void* user_data, amdf_gpu_kfd_doorbell_t* doorbell) {
  (void)user_data;
  return amdf_gpu_kfd_doorbell_destroy(doorbell);
}

static void amdf_gpu_kfd_user_queue_device_doorbell_abandon(
    void* user_data, amdf_gpu_kfd_doorbell_t* doorbell) {
  (void)user_data;
  amdf_gpu_kfd_doorbell_abandon(doorbell);
}

static amdf_status_t amdf_gpu_kfd_user_queue_flush_host_writes(
    void* user_data, amdf_gpu_umd_device_t* device) {
  (void)user_data;
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
  return amdf_gpu_kfd_hdp_publish_host_writes(device->hdp);
}

static const amdf_gpu_kfd_user_queue_native_api_t
    amdf_gpu_kfd_user_queue_native_api = {
        .buffer_create = amdf_gpu_kfd_user_queue_buffer_create,
        .buffer_destroy = amdf_gpu_kfd_user_queue_buffer_destroy,
        .buffer_abandon = amdf_gpu_kfd_user_queue_buffer_abandon,
        .queue_create = amdf_gpu_kfd_user_queue_create_native,
        .queue_enable_cooperative = amdf_gpu_kfd_user_queue_enable_cooperative,
        .queue_set_compute_unit_mask =
            amdf_gpu_kfd_user_queue_set_compute_unit_mask,
        .queue_update = amdf_gpu_kfd_user_queue_update_native,
        .queue_destroy = amdf_gpu_kfd_user_queue_destroy_native,
        .doorbell_map = amdf_gpu_kfd_user_queue_doorbell_map,
        .doorbell_unmap = amdf_gpu_kfd_user_queue_doorbell_unmap,
        .device_doorbell_create =
            amdf_gpu_kfd_user_queue_device_doorbell_create,
        .device_doorbell_destroy =
            amdf_gpu_kfd_user_queue_device_doorbell_destroy,
        .device_doorbell_abandon =
            amdf_gpu_kfd_user_queue_device_doorbell_abandon,
        .vm_fault_query = amdf_gpu_kfd_user_queue_vm_fault_query,
        .flush_host_writes = amdf_gpu_kfd_user_queue_flush_host_writes,
};

const amdf_gpu_kfd_user_queue_native_api_t*
amdf_gpu_kfd_user_queue_default_native_api(void) {
  return &amdf_gpu_kfd_user_queue_native_api;
}
