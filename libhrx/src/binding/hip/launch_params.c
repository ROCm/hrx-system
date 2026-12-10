// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "binding/hip/launch_params.h"

#include <stdint.h>

static bool iree_hip_launch_extra_value_is_marker(void* value) {
  return value == HIP_LAUNCH_PARAM_BUFFER_POINTER ||
         value == HIP_LAUNCH_PARAM_BUFFER_SIZE || value == HIP_LAUNCH_PARAM_END;
}

hipError_t iree_hip_parse_launch_extra(void** extra, void** out_buffer,
                                       size_t* out_buffer_size) {
  if (!extra || !out_buffer || !out_buffer_size) {
    return hipErrorInvalidValue;
  }
  *out_buffer = NULL;
  *out_buffer_size = 0;

  bool saw_buffer = false;
  bool saw_size = false;
  for (iree_host_size_t i = 0; extra[i] != HIP_LAUNCH_PARAM_END; i += 2) {
    void* key = extra[i];
    void* value = extra[i + 1];
    if (value == HIP_LAUNCH_PARAM_END) {
      return hipErrorInvalidValue;
    }

    if (key == HIP_LAUNCH_PARAM_BUFFER_POINTER) {
      if (saw_buffer || iree_hip_launch_extra_value_is_marker(value)) {
        return hipErrorInvalidValue;
      }
      *out_buffer = value;
      saw_buffer = true;
    } else if (key == HIP_LAUNCH_PARAM_BUFFER_SIZE) {
      if (saw_size || !value || iree_hip_launch_extra_value_is_marker(value)) {
        return hipErrorInvalidValue;
      }
      *out_buffer_size = *(const size_t*)value;
      saw_size = true;
    } else {
      return hipErrorInvalidValue;
    }
  }

  if (saw_buffer != saw_size) {
    return hipErrorInvalidValue;
  }
  if (*out_buffer_size != 0 && !*out_buffer) {
    return hipErrorInvalidValue;
  }
  return hipSuccess;
}

hipError_t iree_hip_parse_launch_attributes(
    const hipLaunchAttribute* attributes, unsigned int attribute_count,
    bool* out_cooperative) {
  if (!out_cooperative || (attribute_count != 0 && !attributes)) {
    return hipErrorInvalidValue;
  }
  *out_cooperative = false;

  for (unsigned int i = 0; i < attribute_count; ++i) {
    switch (attributes[i].id) {
      case hipLaunchAttributeIgnore:
        break;
      case hipLaunchAttributeCooperative:
        *out_cooperative |= attributes[i].val.cooperative != 0;
        break;
      case hipLaunchAttributeExtDynDataPrefetch:
        if (!attributes[i].val.dynDataPrefetch) {
          return hipErrorInvalidValue;
        }
        // HRX advertises no dynamic-prefetch regions, so this recognized
        // feature is unavailable rather than malformed.
        return hipErrorNotSupported;
      default:
        // Accepting an attribute without implementing its execution semantics
        // would silently launch a kernel with a different contract.
        return hipErrorInvalidValue;
    }
  }
  return hipSuccess;
}

// Zero limits mean the device exposes no bound for that axis.
static bool iree_hip_launch_dimensions_valid(const uint32_t dimensions[3],
                                             const uint32_t limits[3]) {
  bool valid = true;
  for (iree_host_size_t i = 0; i < 3; ++i) {
    valid &=
        dimensions[i] != 0 && (limits[i] == 0 || dimensions[i] <= limits[i]);
  }
  return valid;
}

static hipError_t iree_hip_validate_launch_geometry(
    iree_hal_streaming_device_t* device, iree_hal_streaming_symbol_t* symbol,
    const uint32_t grid_dim[3], const uint32_t block_dim[3],
    size_t shared_memory_bytes) {
  if (!device) {
    return hipErrorInvalidDevice;
  }
  if (shared_memory_bytes > UINT32_MAX ||
      !iree_hip_launch_dimensions_valid(grid_dim, device->max_grid_dim) ||
      !iree_hip_launch_dimensions_valid(block_dim, device->max_block_dim)) {
    return hipErrorInvalidConfiguration;
  }

  // The product of two 32-bit axes fits in 64 bits. All axes are nonzero.
  uint64_t threads_per_block = (uint64_t)block_dim[0] * block_dim[1];
  if (threads_per_block > UINT64_MAX / block_dim[2]) {
    return hipErrorInvalidConfiguration;
  }
  threads_per_block *= block_dim[2];
  const uint32_t device_max_threads = device->max_threads_per_block;
  const uint32_t symbol_max_threads =
      symbol ? symbol->function_attributes.maximum_threads_per_block : 0;
  if ((device_max_threads != 0 && threads_per_block > device_max_threads) ||
      (symbol_max_threads != 0 && threads_per_block > symbol_max_threads)) {
    return hipErrorInvalidConfiguration;
  }

  if (symbol &&
      iree_all_bits_set(
          symbol->function_attributes.provided_flags,
          IREE_HAL_STREAMING_FUNCTION_ATTRIBUTE_FLAG_DYNAMIC_SHARED_MEMORY)) {
    const uint32_t configured_limit =
        iree_hal_streaming_function_attributes_dynamic_shared_memory_size(
            &symbol->function_attributes);
    if (shared_memory_bytes > configured_limit) {
      return hipErrorInvalidConfiguration;
    }
  } else if (device->max_shared_memory_per_block != 0 &&
             shared_memory_bytes > device->max_shared_memory_per_block) {
    return hipErrorInvalidConfiguration;
  }
  return hipSuccess;
}

hipError_t iree_hip_validate_launch_configuration(
    iree_hal_streaming_device_t* device, iree_hal_streaming_symbol_t* symbol,
    unsigned int grid_dim_x, unsigned int grid_dim_y, unsigned int grid_dim_z,
    unsigned int block_dim_x, unsigned int block_dim_y,
    unsigned int block_dim_z, size_t shared_memory_bytes) {
  const uint32_t grid_dim[3] = {grid_dim_x, grid_dim_y, grid_dim_z};
  const uint32_t block_dim[3] = {block_dim_x, block_dim_y, block_dim_z};
  return iree_hip_validate_launch_geometry(device, symbol, grid_dim, block_dim,
                                           shared_memory_bytes);
}

hipError_t iree_hip_prepare_kernel_launch(
    iree_hal_streaming_device_t* device, iree_hal_streaming_symbol_t* symbol,
    const uint32_t validation_block_dim[3], void** kernel_params, void** extra,
    iree_hal_streaming_dispatch_params_t* params) {
  if ((kernel_params && extra) ||
      (!kernel_params && !extra && symbol->export_info->parameter_count != 0)) {
    return hipErrorInvalidValue;
  }
  const uint32_t* block_dim =
      validation_block_dim ? validation_block_dim : params->block_dim;
  hipError_t result = iree_hip_validate_launch_geometry(
      device, symbol, params->grid_dim, block_dim, params->shared_memory_bytes);
  if (result != hipSuccess) {
    return result;
  }
  // HIP supplies all three exact dimensions for a partial final workgroup.
  if (params->workitem_count[0] &&
      iree_any_bit_set(
          symbol->export_info->flags,
          HRX_EXECUTABLE_EXPORT_FLAG_REQUIRES_UNIFORM_WORKGROUPS)) {
    return hipErrorInvalidValue;
  }

  if (extra) {
    // The native byte image may contain device addresses even in opaque
    // by-value arguments. Preserve the caller's full span.
    result = iree_hip_parse_launch_extra(extra, &params->buffer,
                                         &params->buffer_size);
    if (result != hipSuccess) {
      return result;
    }
    params->flags |= IREE_HAL_STREAMING_DISPATCH_FLAG_PRE_PACKED;
  } else if (kernel_params) {
    params->buffer = kernel_params;
    params->flags |= IREE_HAL_STREAMING_DISPATCH_FLAG_ARGS_ARRAY;
  }
  return hipSuccess;
}
