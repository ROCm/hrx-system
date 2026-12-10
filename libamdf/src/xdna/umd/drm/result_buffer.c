// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/xdna/umd/result_buffer.h"

#include <string.h>
#include <sys/ioctl.h>

#include "libamdf/src/platform/linux/file.h"
#include "libamdf/src/xdna/umd/drm/context.h"
#include "libamdf/src/xdna/umd/drm/memory.h"

amdf_status_t amdf_xdna_umd_context_query_result_buffer_info(
    amdf_xdna_umd_context_t* context,
    amdf_xdna_result_buffer_info_t* out_info) {
  const uint64_t page_size = context->device->page_size;
  // The controller debug descriptor counts bytes in a 32-bit field.
  const uint64_t maximum = context->controller_capacity != 0
                               ? UINT32_MAX & ~(page_size - 1)
                               : context->device->heap.byte_length;
  *out_info = (amdf_xdna_result_buffer_info_t){
      .binding_mode = AMDF_XDNA_RESULT_BUFFER_BINDING_WHOLE_MEMORY,
      .minimum_byte_length = page_size,
      .maximum_byte_length = maximum,
      .byte_offset_alignment = page_size,
      .byte_length_granularity = page_size,
      .timer_clock.counter_bit_count = context->controller_capacity ? 0 : 64,
  };
  return AMDF_STATUS_OK;
}

amdf_status_t amdf_xdna_umd_context_result_buffer(
    amdf_xdna_umd_context_t* context,
    amdf_xdna_result_buffer_operation_t operation,
    amdf_xdna_umd_memory_t* memory, uint64_t byte_offset,
    uint64_t byte_length) {
  // Common admission requires a page-aligned whole allocation.
  (void)byte_offset;
  if (operation == AMDF_XDNA_RESULT_BUFFER_OPERATION_COLLECT) {
    const struct amdxdna_drm_sync_bo request = {
        .handle = memory->buffer.handle,
        .direction = SYNC_DIRECT_FROM_DEVICE,
        .size = byte_length,
    };
    return ioctl(context->device->descriptor, DRM_IOCTL_AMDXDNA_SYNC_BO,
                 &request) == 0
               ? AMDF_STATUS_OK
               : amdf_linux_error(errno);
  }
  const bool attaching = operation == AMDF_XDNA_RESULT_BUFFER_OPERATION_ATTACH;
  struct amdxdna_drm_config_hwctx request = {
      .handle = context->handle,
      .param_type = attaching ? DRM_AMDXDNA_HWCTX_ASSIGN_DBG_BUF
                              : DRM_AMDXDNA_HWCTX_REMOVE_DBG_BUF,
      .param_val = memory->buffer.handle,
  };
  uint8_t descriptor[sizeof(struct amdxdna_fw_buffer_metadata) +
                     sizeof(struct amdxdna_uc_info_entry)];
  if (context->controller_capacity != 0) {
    // Firmware can latch both the address and append position on the first
    // command, even if it emits no results. Removing and assigning a new BO
    // can then succeed in the driver while writers still target the old BO.
    // Queue recreation preserves this context's submission frontier.
    if (attaching && context->last_native_sequence != 0) {
      return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
    }
    // The primary controller appends records to the whole destination.
    // CONFIG_HWCTX copies the variable-length descriptor before returning.
    const struct amdxdna_fw_buffer_metadata metadata = {
        .buf_type = AMDXDNA_FW_BUF_DEBUG,
        .num_ucs = 1,
        .bo_handle = memory->buffer.handle,
    };
    const struct amdxdna_uc_info_entry slice = {
        .index = 0,
        .size = (uint32_t)byte_length,
    };
    memcpy(descriptor, &metadata, sizeof(metadata));
    memcpy(descriptor + sizeof(metadata), &slice, sizeof(slice));
    request.param_type = attaching ? DRM_AMDXDNA_HWCTX_ASSIGN_FW_BUF
                                   : DRM_AMDXDNA_HWCTX_REMOVE_FW_BUF;
    request.param_val = (uintptr_t)descriptor;
    request.param_val_size = sizeof(descriptor);
  }
  if (ioctl(context->device->descriptor, DRM_IOCTL_AMDXDNA_CONFIG_HWCTX,
            &request) == 0) {
    return AMDF_STATUS_OK;
  }
  const int error = errno;
  // Missing ioctl/provider controls reject before attachment. EINVAL also
  // reports failures after a debug-BO command was submitted, so it cannot
  // establish that native ownership is unchanged.
  if (operation == AMDF_XDNA_RESULT_BUFFER_OPERATION_ATTACH &&
      (error == ENOTTY || error == EOPNOTSUPP)) {
    return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
  }
  return amdf_linux_error(error);
}
