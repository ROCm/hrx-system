// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/xdna/umd/firmware_trace.h"

#include <drm/amdxdna_accel.h>
#include <string.h>
#include <sys/ioctl.h>

#include "libamdf/src/platform/linux/file.h"
#include "libamdf/src/xdna/umd/drm/device.h"

static amdf_status_t amdf_linux_xdna_trace_error(int error) {
  return error == EOPNOTSUPP || error == ENOTTY
             ? amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED)
             : amdf_linux_error(error);
}

amdf_status_t amdf_xdna_umd_context_query_firmware_trace_info(
    amdf_xdna_umd_context_t* context,
    amdf_xdna_context_firmware_trace_info_t* out_info) {
  // SDK BY_ID uses an initial-namespace PID and searches all visible clients.
  // A namespace-local PID can select another owner on drivers with per-client
  // context IDs. This provider needs a file-owned native lookup to prove the
  // association; a successful global PID/ID lookup is insufficient.
  (void)context;
  (void)out_info;
  return amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED);
}

amdf_status_t amdf_xdna_umd_query_firmware_trace_info(
    amdf_xdna_umd_device_t* device, amdf_xdna_firmware_trace_info_t* out_info) {
  struct amdxdna_drm_get_dpt_state state = {0};
  struct amdxdna_drm_get_array request = {
      .param = DRM_AMDXDNA_FW_TRACE_CONFIG,
      .element_size = sizeof(state),
      .num_element = 1,
      .buffer = (uint64_t)(uintptr_t)&state,
  };
  if (ioctl(device->descriptor, DRM_IOCTL_AMDXDNA_GET_ARRAY, &request) != 0) {
    const int error = errno;
    // DRM returns EINVAL when GET_ARRAY has no ioctl slot. This fixed,
    // read-only state query has no caller-controlled native arguments; its
    // rejection means the service is unavailable. Variable reads and recorder
    // configuration preserve EINVAL because their arguments can be rejected.
    return error == EINVAL ? amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED)
                           : amdf_linux_xdna_trace_error(error);
  }
  if (state.status > 1 || request.element_size != sizeof(state) ||
      request.num_element != 1) {
    return amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL);
  }
  *out_info = (amdf_xdna_firmware_trace_info_t){
      .enabled = state.status,
      .categories = state.status ? state.config : 0,
      .format_version = state.status ? state.version : 0,
      .buffer_alignment = 8,
      .minimum_buffer_byte_length = sizeof(struct amdxdna_dpt_metadata) + 32,
      .recommended_buffer_byte_length =
          sizeof(struct amdxdna_dpt_metadata) + 4 * 1024 * 1024,
  };
  return AMDF_STATUS_OK;
}

amdf_status_t amdf_xdna_umd_configure_firmware_trace(
    amdf_xdna_umd_device_t* device, uint32_t enabled, uint32_t categories) {
  struct amdxdna_drm_set_dpt_state configuration = {
      .action = enabled,
      .config = enabled ? categories : 0,
  };
  struct amdxdna_drm_set_state request = {
      .param = DRM_AMDXDNA_SET_FW_TRACE_STATE,
      .buffer_size = sizeof(configuration),
      .buffer = (uint64_t)(uintptr_t)&configuration,
  };
  return ioctl(device->descriptor, DRM_IOCTL_AMDXDNA_SET_STATE, &request) == 0
             ? AMDF_STATUS_OK
             : amdf_linux_xdna_trace_error(errno);
}

amdf_status_t amdf_xdna_umd_read_firmware_trace(
    amdf_xdna_umd_device_t* device, uint64_t position, void* buffer,
    uint32_t buffer_byte_length, amdf_observation_read_result_t* out_result) {
  if (buffer_byte_length < sizeof(struct amdxdna_dpt_metadata) + 32) {
    return amdf_make_api_status(AMDF_STATUS_CODE_BUFFER_TOO_SMALL);
  }
  const uint32_t capacity =
      (buffer_byte_length - sizeof(struct amdxdna_dpt_metadata)) & ~31u;
  struct amdxdna_dpt_metadata metadata = {.offset = position};
  memcpy((uint8_t*)buffer + capacity, &metadata, sizeof(metadata));
  struct amdxdna_drm_get_array request = {
      .param = DRM_AMDXDNA_FW_TRACE,
      .element_size = capacity + sizeof(metadata),
      .num_element = 1,
      .buffer = (uint64_t)(uintptr_t)buffer,
  };
  const int native_result =
      ioctl(device->descriptor, DRM_IOCTL_AMDXDNA_GET_ARRAY, &request);
  const int error = errno;
  if (native_result != 0 && error != ESTALE) {
    return amdf_linux_xdna_trace_error(error);
  }
  memcpy(&metadata, (uint8_t*)buffer + capacity, sizeof(metadata));
  amdf_observation_read_result_t result = {.next_position = metadata.offset};
  if (native_result != 0) {
    result.lost_byte_length = UINT64_MAX;
    result.flags =
        AMDF_OBSERVATION_READ_FLAG_RESTART | AMDF_OBSERVATION_READ_FLAG_GAP;
  } else {
    if (metadata.size > capacity || metadata.offset < position ||
        metadata.offset - position < metadata.size) {
      return amdf_make_api_status(AMDF_STATUS_CODE_INTERNAL);
    }
    result.byte_length = metadata.size;
    result.lost_byte_length = metadata.offset - position - metadata.size;
    if (result.lost_byte_length != 0) {
      result.flags = AMDF_OBSERVATION_READ_FLAG_GAP;
    }
  }
  *out_result = result;
  return AMDF_STATUS_OK;
}
