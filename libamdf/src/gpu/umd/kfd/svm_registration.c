// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#define _GNU_SOURCE
#include "libamdf/src/gpu/umd/kfd/svm_registration.h"

#include <linux/kfd_ioctl.h>
#include <sys/ioctl.h>

#include "libamdf/src/allocator.h"
#include "libamdf/src/platform/linux/file.h"

static void amdf_gpu_kfd_svm_append_device(struct kfd_ioctl_svm_args* arguments,
                                           uint32_t gpu_id) {
  for (uint32_t i = 0; i < arguments->nattr; ++i) {
    if (arguments->attrs[i].type == KFD_IOCTL_SVM_ATTR_ACCESS_IN_PLACE &&
        arguments->attrs[i].value == gpu_id) {
      return;
    }
  }
  arguments->attrs[arguments->nattr++] = (struct kfd_ioctl_svm_attribute){
      .type = KFD_IOCTL_SVM_ATTR_ACCESS_IN_PLACE,
      .value = gpu_id,
  };
}

static amdf_status_t amdf_gpu_kfd_svm_apply_attributes(
    amdf_gpu_umd_device_t* device, struct kfd_ioctl_svm_args* arguments) {
  const size_t attribute_byte_length =
      (size_t)arguments->nattr * sizeof(arguments->attrs[0]);
  const unsigned long request =
      AMDKFD_IOC_SVM + (attribute_byte_length << _IOC_SIZESHIFT);
  // KFD can apply attributes before page invalidation interrupts mapping.
  // Reapplying the same policy lets KFD finish incomplete ranges. Yield to
  // pending releases between attempts. KFD exposes no progress count, so
  // bound repeated invalidations even if the pages never stabilize.
  const uint32_t invalidation_limit = 8;
  uint32_t invalidation_count = 0;
  int error;
  do {
    amdf_gpu_kfd_device_lock_memory(device,
                                    AMDF_GPU_KFD_MEMORY_PRIORITY_ACQUIRE);
    const int result = ioctl(device->descriptor, request, arguments);
    error = result == 0 ? 0 : errno;
    amdf_gpu_kfd_device_unlock_memory(device);
  } while (error == EINTR ||
           (error == EAGAIN && ++invalidation_count < invalidation_limit));
  return error == 0 ? AMDF_STATUS_OK : amdf_linux_error(error);
}

amdf_status_t amdf_gpu_kfd_svm_register_host_memory(
    amdf_gpu_umd_device_t* device,
    const amdf_gpu_kfd_svm_registration_info_t* info) {
  // One access attribute per input device plus the SET_FLAGS and CLR_FLAGS
  // attributes. Deduplication can only reduce the encoded native request.
  const size_t maximum_attribute_count = (size_t)info->peer_count + 3;
  const size_t ioctl_size_limit = ((size_t)1 << _IOC_SIZEBITS) - 1;
  if (maximum_attribute_count >
      (ioctl_size_limit - sizeof(struct kfd_ioctl_svm_args)) /
          sizeof(struct kfd_ioctl_svm_attribute)) {
    return amdf_make_api_status(AMDF_STATUS_CODE_OUT_OF_RANGE);
  }
  const size_t allocation_byte_length =
      sizeof(struct kfd_ioctl_svm_args) +
      maximum_attribute_count * sizeof(struct kfd_ioctl_svm_attribute);
  struct kfd_ioctl_svm_args* arguments = NULL;
  amdf_status_t status =
      amdf_calloc(device->host_allocator, allocation_byte_length,
                  amdf_alignof(struct kfd_ioctl_svm_args), (void**)&arguments);
  if (!amdf_status_is_ok(status)) {
    return status;
  }

  arguments->start_addr = (uintptr_t)info->page_pointer;
  arguments->size = info->page_byte_length;
  arguments->op = KFD_IOCTL_SVM_OP_SET_ATTR;
  amdf_gpu_kfd_svm_append_device(arguments, device->topology.gpu_id);
  for (uint32_t i = 0; i < info->peer_count; ++i) {
    amdf_gpu_kfd_svm_append_device(arguments,
                                   info->peer_devices[i]->topology.gpu_id);
  }

  // Range attributes persist across repeated registration calls. Set every
  // property in this contract and clear its complement in the same native
  // transaction. Read-mostly and hive-local remain independently owned advice.
  uint32_t set_flags = KFD_IOCTL_SVM_FLAG_HOST_ACCESS;
  uint32_t clear_flags = KFD_IOCTL_SVM_FLAG_EXT_COHERENT;
  if ((info->flags & AMDF_MEMORY_FLAG_HOST_COHERENT) != 0) {
    set_flags |= KFD_IOCTL_SVM_FLAG_COHERENT;
  } else {
    clear_flags |= KFD_IOCTL_SVM_FLAG_COHERENT;
  }
  if ((info->device_access & AMDF_MEMORY_ACCESS_WRITE) == 0) {
    set_flags |= KFD_IOCTL_SVM_FLAG_GPU_RO;
  } else {
    clear_flags |= KFD_IOCTL_SVM_FLAG_GPU_RO;
  }
  if ((info->device_access & AMDF_MEMORY_ACCESS_EXECUTE) != 0) {
    set_flags |= KFD_IOCTL_SVM_FLAG_GPU_EXEC;
  } else {
    clear_flags |= KFD_IOCTL_SVM_FLAG_GPU_EXEC;
  }
  arguments->attrs[arguments->nattr++] = (struct kfd_ioctl_svm_attribute){
      .type = KFD_IOCTL_SVM_ATTR_SET_FLAGS,
      .value = set_flags,
  };
  arguments->attrs[arguments->nattr++] = (struct kfd_ioctl_svm_attribute){
      .type = KFD_IOCTL_SVM_ATTR_CLR_FLAGS,
      .value = clear_flags,
  };

  status = amdf_gpu_kfd_svm_apply_attributes(device, arguments);
  amdf_free(device->host_allocator, arguments);
  return status;
}
