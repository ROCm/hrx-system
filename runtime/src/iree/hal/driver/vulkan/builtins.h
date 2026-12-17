// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_VULKAN_BUILTINS_H_
#define IREE_HAL_DRIVER_VULKAN_BUILTINS_H_

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/driver/vulkan/atomic.h"
#include "iree/hal/driver/vulkan/buffer.h"
#include "iree/hal/driver/vulkan/util/libvulkan.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Bytes available for inline arguments following the BDA dispatch root.
#define IREE_HAL_VULKAN_BUILTIN_ARGUMENT_SIZE 32

// Device-owned pipelines used by queue submissions and command buffer replay.
struct iree_hal_vulkan_builtins_t {
  // Shared BDA layout with no descriptor sets.
  VkPipelineLayout pipeline_layout;
  // Strided fills and byte stores at the edges of fills and inline updates.
  VkPipeline fill;
  // Device-scope 32-bit memory operations, or VK_NULL_HANDLE.
  VkPipeline atomic_32;
  // Device-scope 64-bit memory operations, or VK_NULL_HANDLE.
  VkPipeline atomic_64;
};

// Creates only the pipelines supported by the enabled logical device features.
iree_status_t iree_hal_vulkan_builtins_initialize(
    const iree_hal_vulkan_device_syms_t* syms, VkDevice logical_device,
    iree_hal_vulkan_features_t enabled_features,
    iree_hal_vulkan_builtins_t* out_builtins);

void iree_hal_vulkan_builtins_deinitialize(
    const iree_hal_vulkan_device_syms_t* syms, VkDevice logical_device,
    iree_hal_vulkan_builtins_t* builtins);

// Records a copy using bounded native region arrays. Dense endpoints use one
// native region; rectangular copies allocate no per-row storage or pipelines.
void iree_hal_vulkan_builtins_record_copy_region(
    const iree_hal_vulkan_device_syms_t* syms, VkCommandBuffer command_buffer,
    VkBuffer source, VkDeviceSize source_offset, VkBuffer target,
    VkDeviceSize target_offset, const iree_hal_transfer_region_t* region);

// Expands a validated 1-, 2-, or 4-byte pattern into one word.
uint32_t iree_hal_vulkan_expand_fill_pattern(const void* pattern,
                                             iree_host_size_t pattern_length);

// Every row repeats the same pattern and ends on a pattern boundary. Fold
// adjacent rows or interleaved slices into contiguous runs in either order.
// Each pass eliminates one dimension without including any padding. Unused
// strides are zero so every returned boundary participates in alignment.
static inline iree_hal_fill_region_t iree_hal_vulkan_coalesce_fill_region(
    const iree_hal_fill_region_t* region) {
  iree_hal_fill_region_t runs = {
      .row_length = region->row_length,
      .row_count = region->row_count,
      .slice_count = region->slice_count,
      .target_strides =
          {
              .row_stride =
                  region->row_count > 1 ? region->target_strides.row_stride : 0,
              .slice_stride = region->slice_count > 1
                                  ? region->target_strides.slice_stride
                                  : 0,
          },
  };
  for (int i = 0; i < 2; ++i) {
    if (runs.target_strides.row_stride == runs.row_length) {
      runs.row_length *= runs.row_count;
      runs.row_count = 1;
      runs.target_strides.row_stride = 0;
    } else if (runs.target_strides.slice_stride == runs.row_length) {
      runs.row_length *= runs.slice_count;
      runs.slice_count = 1;
      runs.target_strides.slice_stride = 0;
    } else {
      break;
    }
  }
  return runs;
}

// Records a coalesced fill region. Transfer-only queues pass |staging|,
// with two copies of |pattern| when any edge requires a byte copy. Compute
// queues pass NULL and store edge bytes through |target|'s device address.
void iree_hal_vulkan_builtins_record_fill(
    const iree_hal_vulkan_device_syms_t* syms,
    const iree_hal_vulkan_builtins_t* builtins, VkCommandBuffer command_buffer,
    iree_hal_vulkan_resolved_buffer_t target, uint32_t pattern,
    const iree_hal_fill_region_t* region,
    const iree_hal_vulkan_resolved_buffer_t* staging);

// Records up to IREE_HAL_COMMAND_BUFFER_MAX_UPDATE_SIZE bytes. Only compute
// queues use this path for unaligned ranges. Source bytes are captured inline.
void iree_hal_vulkan_builtins_record_update(
    const iree_hal_vulkan_device_syms_t* syms,
    const iree_hal_vulkan_builtins_t* builtins, VkCommandBuffer command_buffer,
    iree_hal_vulkan_resolved_buffer_t target, const uint8_t* source,
    VkDeviceSize length);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_VULKAN_BUILTINS_H_
