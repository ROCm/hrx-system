// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef AMDF_SRC_GPU_UMD_KFD_USER_QUEUE_NATIVE_H_
#define AMDF_SRC_GPU_UMD_KFD_USER_QUEUE_NATIVE_H_

#include <drm/amdgpu_drm.h>
#include <linux/kfd_ioctl.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "amdf/amdf.h"
#include "libamdf/src/gpu/umd/kfd/buffer.h"
#include "libamdf/src/gpu/umd/kfd/doorbell.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Native operations beneath the transactional KFD queue owner.
typedef struct amdf_gpu_kfd_user_queue_native_api_t {
  // Opaque state passed to every operation.
  void* user_data;
  // Creates one mapped KFD allocation, returning any failed step and
  // rollback status separately. Only success publishes the buffer and views.
  amdf_status_t (*buffer_create)(
      void* user_data, amdf_gpu_umd_device_t* device,
      const amdf_gpu_kfd_buffer_create_info_t* create_info,
      amdf_gpu_kfd_buffer_t** out_buffer,
      amdf_gpu_kfd_buffer_result_t* out_result,
      amdf_memory_create_step_t* out_failed_step,
      amdf_status_t* out_rollback_status);
  // Releases one mapped KFD allocation, retaining it on failure.
  amdf_status_t (*buffer_destroy)(void* user_data,
                                  amdf_gpu_kfd_buffer_t* buffer);
  // Frees only host bookkeeping, leaving native backing and mappings intact
  // after terminal queue release or construction rollback failure.
  void (*buffer_abandon)(void* user_data, amdf_gpu_kfd_buffer_t* buffer);
  // Creates one KFD queue and publishes native output fields only on success.
  amdf_status_t (*queue_create)(
      void* user_data, amdf_gpu_umd_device_t* device,
      struct kfd_ioctl_create_queue_args* inout_arguments);
  // Establishes cooperative scheduling on an unpublished live queue. Failure
  // may retain native admission progress; the queue must still be destroyed.
  // Successful queue destruction consumes any established admission.
  amdf_status_t (*queue_enable_cooperative)(void* user_data,
                                            amdf_gpu_umd_device_t* device,
                                            uint32_t queue_identifier);
  // Applies a validated logical CU mask to an unpublished empty queue. The
  // mask is borrowed for this call. Failure requires ordinary queue rollback.
  amdf_status_t (*queue_set_compute_unit_mask)(void* user_data,
                                               amdf_gpu_umd_device_t* device,
                                               uint32_t queue_identifier,
                                               uint32_t bit_count,
                                               const uint32_t* mask);
  // Disconnects or reconnects an existing queue. Failure does not prove its
  // native mapping state; the owner preserves all backing until destruction.
  amdf_status_t (*queue_update)(
      void* user_data, amdf_gpu_umd_device_t* device,
      const struct kfd_ioctl_update_queue_args* arguments);
  // Attempts to destroy one KFD queue. Failure retains the native error domain
  // and establishes no quiescence, regardless of identifier consumption.
  amdf_status_t (*queue_destroy)(void* user_data, amdf_gpu_umd_device_t* device,
                                 uint32_t queue_identifier);
  // Maps one page-aligned KFD doorbell aperture. Failure leaves the output
  // unchanged.
  amdf_status_t (*doorbell_map)(void* user_data, amdf_gpu_umd_device_t* device,
                                uint64_t native_byte_offset, size_t byte_length,
                                void** out_mapping);
  // Releases one complete KFD doorbell aperture, retaining it on failure.
  amdf_status_t (*doorbell_unmap)(void* user_data, void* mapping,
                                  size_t byte_length);
  // Creates a queue-owned GPU view with the same failure contract as backing.
  amdf_status_t (*device_doorbell_create)(
      void* user_data, amdf_gpu_umd_device_t* device, size_t byte_length,
      amdf_gpu_kfd_doorbell_t** out_doorbell, uint64_t* out_device_address,
      amdf_memory_create_step_t* out_failed_step,
      amdf_status_t* out_rollback_status);
  // Consumes the GPU view on every result after successful queue retirement.
  amdf_status_t (*device_doorbell_destroy)(void* user_data,
                                           amdf_gpu_kfd_doorbell_t* doorbell);
  // Consumes only bookkeeping when native queue retirement is unproven.
  void (*device_doorbell_abandon)(void* user_data,
                                  amdf_gpu_kfd_doorbell_t* doorbell);
  // Samples the fault cache of the device's own render-file VM, not global
  // hardware state. Failure leaves the output unchanged.
  amdf_status_t (*vm_fault_query)(
      void* user_data, amdf_gpu_umd_device_t* device,
      struct drm_amdgpu_info_gpuvm_fault* out_fault);
  // Completes host command stores through this device's qualified HDP mapping.
  // No command-ring load, allocation, or memory-management lock is involved.
  amdf_status_t (*flush_host_writes)(void* user_data,
                                     amdf_gpu_umd_device_t* device);
} amdf_gpu_kfd_user_queue_native_api_t;

// Placement and steady-state publication requirements of an activated device.
amdf_queue_family_placement_info_t amdf_gpu_kfd_user_queue_placement(
    const amdf_gpu_umd_device_t* device,
    amdf_queue_command_type_t command_type);

// Returns the production KFD queue operation table.
const amdf_gpu_kfd_user_queue_native_api_t*
amdf_gpu_kfd_user_queue_default_native_api(void);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // AMDF_SRC_GPU_UMD_KFD_USER_QUEUE_NATIVE_H_
