// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/vulkan/builtins.h"

#include <string.h>

#include "iree/hal/driver/vulkan/executable.h"

typedef struct iree_hal_vulkan_fill_constants_t {
  // Word-aligned physical address as two 32-bit components.
  uint32_t base[2];
  // Source bytes aligned to the containing word.
  uint32_t pattern;
  // Offset of the first useful byte within that word.
  uint32_t offset;
  // Number of useful bytes per row.
  uint32_t row_length;
  // Byte displacement between adjacent rows.
  uint32_t row_stride;
  // Byte displacement between adjacent slices.
  uint32_t slice_stride;
} iree_hal_vulkan_fill_constants_t;

static_assert(sizeof(iree_hal_vulkan_fill_constants_t) == 28 &&
                  sizeof(iree_hal_vulkan_fill_constants_t) <=
                      IREE_HAL_VULKAN_BUILTIN_ARGUMENT_SIZE,
              "push constant layout must match fill.loom");

iree_status_t iree_hal_vulkan_builtins_initialize(
    const iree_hal_vulkan_device_syms_t* syms, VkDevice logical_device,
    iree_hal_vulkan_features_t enabled_features,
    iree_hal_vulkan_builtins_t* out_builtins) {
  memset(out_builtins, 0, sizeof(*out_builtins));
  IREE_RETURN_IF_ERROR(iree_hal_vulkan_create_bda_layout(
      syms, logical_device,
      sizeof(iree_hal_vulkan_bda_dispatch_root_v1_t) +
          IREE_HAL_VULKAN_BUILTIN_ARGUMENT_SIZE,
      &out_builtins->pipeline_layout));

  // Device scope covers a queue family with vulkanMemoryModel disabled and
  // the entire device when vulkanMemoryModelDeviceScope is enabled. In
  // between, only QueueFamily is legal for the shared partial-word atomics.
  const bool requires_queue_family_scope =
      iree_any_bit_set(enabled_features.general,
                       IREE_HAL_VULKAN_FEATURE_ENABLE_VULKAN_MEMORY_MODEL) &&
      !iree_any_bit_set(
          enabled_features.general,
          IREE_HAL_VULKAN_FEATURE_ENABLE_VULKAN_MEMORY_MODEL_DEVICE_SCOPE);
  iree_status_t status = iree_hal_vulkan_create_builtin_pipeline(
      syms, logical_device, out_builtins->pipeline_layout,
      requires_queue_family_scope ? IREE_SV("fill_queue_family.spv")
                                  : IREE_SV("fill.spv"),
      &out_builtins->fill);
  const iree_hal_atomic_capabilities_t capabilities =
      iree_hal_vulkan_atomic_capabilities(enabled_features);
  if (iree_status_is_ok(status) && capabilities.operations.device_scope_32) {
    status = iree_hal_vulkan_create_builtin_pipeline(
        syms, logical_device, out_builtins->pipeline_layout,
        IREE_SV("atomic_32.spv"), &out_builtins->atomic_32);
  }
  if (iree_status_is_ok(status) && capabilities.operations.device_scope_64) {
    status = iree_hal_vulkan_create_builtin_pipeline(
        syms, logical_device, out_builtins->pipeline_layout,
        IREE_SV("atomic_64.spv"), &out_builtins->atomic_64);
  }
  if (!iree_status_is_ok(status)) {
    iree_hal_vulkan_builtins_deinitialize(syms, logical_device, out_builtins);
  }
  return status;
}

void iree_hal_vulkan_builtins_deinitialize(
    const iree_hal_vulkan_device_syms_t* syms, VkDevice logical_device,
    iree_hal_vulkan_builtins_t* builtins) {
  if (!builtins->pipeline_layout) {
    return;
  }
  iree_vkDestroyPipeline(IREE_VULKAN_DEVICE(syms), logical_device,
                         builtins->atomic_64, NULL);
  iree_vkDestroyPipeline(IREE_VULKAN_DEVICE(syms), logical_device,
                         builtins->atomic_32, NULL);
  iree_vkDestroyPipeline(IREE_VULKAN_DEVICE(syms), logical_device,
                         builtins->fill, NULL);
  iree_vkDestroyPipelineLayout(IREE_VULKAN_DEVICE(syms), logical_device,
                               builtins->pipeline_layout, NULL);
  memset(builtins, 0, sizeof(*builtins));
}

void iree_hal_vulkan_builtins_record_copy_region(
    const iree_hal_vulkan_device_syms_t* syms, VkCommandBuffer command_buffer,
    VkBuffer source, VkDeviceSize source_offset, VkBuffer target,
    VkDeviceSize target_offset, const iree_hal_transfer_region_t* region) {
  if (iree_hal_transfer_range_is_linear(region->row_length, region->row_count,
                                        region->slice_count,
                                        &region->source_strides) &&
      iree_hal_transfer_range_is_linear(region->row_length, region->row_count,
                                        region->slice_count,
                                        &region->target_strides)) {
    const VkBufferCopy copy = {.srcOffset = source_offset,
                               .dstOffset = target_offset,
                               .size = iree_hal_transfer_region_length(region)};
    iree_vkCmdCopyBuffer(IREE_VULKAN_DEVICE(syms), command_buffer, source,
                         target, 1, &copy);
    return;
  }
  VkBufferCopy copies[64];
  uint32_t count = 0;
  for (uint64_t slice = 0; slice < region->slice_count; ++slice) {
    for (uint64_t row = 0; row < region->row_count; ++row) {
      copies[count++] = (VkBufferCopy){
          .srcOffset =
              source_offset +
              (region->row_count > 1 ? row * region->source_strides.row_stride
                                     : 0) +
              (region->slice_count > 1
                   ? slice * region->source_strides.slice_stride
                   : 0),
          .dstOffset =
              target_offset +
              (region->row_count > 1 ? row * region->target_strides.row_stride
                                     : 0) +
              (region->slice_count > 1
                   ? slice * region->target_strides.slice_stride
                   : 0),
          .size = region->row_length,
      };
      if (count == IREE_ARRAYSIZE(copies)) {
        iree_vkCmdCopyBuffer(IREE_VULKAN_DEVICE(syms), command_buffer, source,
                             target, count, copies);
        count = 0;
      }
    }
  }
  if (count) {
    iree_vkCmdCopyBuffer(IREE_VULKAN_DEVICE(syms), command_buffer, source,
                         target, count, copies);
  }
}

uint32_t iree_hal_vulkan_expand_fill_pattern(const void* pattern,
                                             iree_host_size_t pattern_length) {
  uint32_t word = 0;
  memcpy(&word, pattern, pattern_length);
  if (pattern_length == 1) {
    word |= word << 8;
  }
  if (pattern_length <= 2) {
    word |= word << 16;
  }
  return word;
}

// Each dimension fits both the remaining span and the Vulkan minimum grid.
// HAL admission bounds the full span, so the product cannot overflow.
static uint64_t iree_hal_vulkan_fill_tile_count(uint64_t count, uint64_t stride,
                                                uint64_t remaining) {
  count = iree_min(count, UINT64_C(65535));
  return (count - 1) * stride <= remaining ? count : 1 + remaining / stride;
}

// The last byte of a tile fits in a signed 32-bit access-chain displacement,
// including up to three bytes before the origin. Splitting columns at a word
// multiple preserves the pattern phase. Y and Z fit the Vulkan minimum grid.
static iree_hal_fill_region_t iree_hal_vulkan_fill_tile(
    const iree_hal_fill_region_t* region) {
  const uint64_t capacity = INT32_MAX - 3;
  iree_hal_fill_region_t tile = *region;
  tile.row_length = iree_min(region->row_length, capacity);
  if (region->row_count > 1) {
    tile.row_count = iree_hal_vulkan_fill_tile_count(
        region->row_count, region->target_strides.row_stride,
        capacity - tile.row_length);
  }
  if (region->slice_count > 1) {
    const uint64_t slice_length = iree_hal_transfer_range_length(
        tile.row_length, tile.row_count, 1, &region->target_strides);
    tile.slice_count = iree_hal_vulkan_fill_tile_count(
        region->slice_count, region->target_strides.slice_stride,
        capacity - slice_length);
  }
  return tile;
}

static void iree_hal_vulkan_dispatch_fill(
    const iree_hal_vulkan_device_syms_t* syms, VkCommandBuffer command_buffer,
    VkPipelineLayout layout, VkDeviceAddress address, uint32_t pattern,
    const iree_hal_fill_region_t* tile) {
  const iree_hal_vulkan_fill_constants_t constants = {
      .base = {(uint32_t)address & ~3u, (uint32_t)(address >> 32)},
      .pattern = pattern,
      .offset = (uint32_t)address & 3u,
      .row_length = (uint32_t)tile->row_length,
      .row_stride =
          tile->row_count > 1 ? (uint32_t)tile->target_strides.row_stride : 0,
      .slice_stride = tile->slice_count > 1
                          ? (uint32_t)tile->target_strides.slice_stride
                          : 0,
  };
  iree_vkCmdPushConstants(IREE_VULKAN_DEVICE(syms), command_buffer, layout,
                          VK_SHADER_STAGE_COMPUTE_BIT,
                          sizeof(iree_hal_vulkan_bda_dispatch_root_v1_t),
                          sizeof(constants), &constants);
  // A row may start anywhere within its first word. Wide rows iterate with
  // a grid stride in X. Each Y/Z invocation pair owns one row.
  const uint32_t words = (constants.row_length + 6u) / 4u;
  const uint32_t groups = iree_min((words + 63u) / 64u, 256u);
  iree_vkCmdDispatch(IREE_VULKAN_DEVICE(syms), command_buffer, groups,
                     (uint32_t)tile->row_count, (uint32_t)tile->slice_count);
}

static void iree_hal_vulkan_record_fill_tiles(
    const iree_hal_vulkan_device_syms_t* syms, VkCommandBuffer command_buffer,
    VkPipelineLayout layout, VkDeviceAddress origin, uint32_t pattern,
    const iree_hal_fill_region_t* region) {
  const iree_hal_fill_region_t tile = iree_hal_vulkan_fill_tile(region);
  iree_hal_fill_region_t part = tile;
  for (uint64_t z = 0; z < region->slice_count; z += part.slice_count) {
    part.slice_count = iree_min(tile.slice_count, region->slice_count - z);
    for (uint64_t y = 0; y < region->row_count; y += part.row_count) {
      part.row_count = iree_min(tile.row_count, region->row_count - y);
      const VkDeviceAddress row_address =
          origin + (z ? z * region->target_strides.slice_stride : 0) +
          (y ? y * region->target_strides.row_stride : 0);
      for (uint64_t x = 0; x < region->row_length; x += part.row_length) {
        part.row_length = iree_min(tile.row_length, region->row_length - x);
        iree_hal_vulkan_dispatch_fill(syms, command_buffer, layout,
                                      row_address + x, pattern, &part);
      }
    }
  }
}

// Partition a linear range into bytes sharing the first word, whole words,
// and bytes sharing the last word. A range fitting in a partial word has
// only one edge, including when the first byte is word aligned.
typedef struct iree_hal_vulkan_word_range_t {
  // Bytes preceding the aligned interior.
  uint32_t head;
  // Bytes in the aligned interior.
  VkDeviceSize body;
  // Bytes following the aligned interior.
  uint32_t tail;
} iree_hal_vulkan_word_range_t;

static iree_hal_vulkan_word_range_t iree_hal_vulkan_split_words(
    VkDeviceSize offset, VkDeviceSize length) {
  const uint32_t alignment = (4u - (uint32_t)(offset & 3u)) & 3u;
  const uint32_t head = (uint32_t)iree_min(length, alignment);
  const uint32_t tail = (uint32_t)((length - head) & 3u);
  return (iree_hal_vulkan_word_range_t){head, length - head - tail, tail};
}

static void iree_hal_vulkan_record_fill_edge(
    const iree_hal_vulkan_device_syms_t* syms, VkCommandBuffer command_buffer,
    const iree_hal_vulkan_builtins_t* builtins,
    iree_hal_vulkan_resolved_buffer_t target, VkDeviceSize offset,
    uint32_t length, uint32_t pattern,
    const iree_hal_vulkan_resolved_buffer_t* staging) {
  if (staging) {
    const VkBufferCopy copy = {
        .srcOffset = staging->offset + (offset & 3u),
        .dstOffset = target.offset + offset,
        .size = length,
    };
    iree_vkCmdCopyBuffer(IREE_VULKAN_DEVICE(syms), command_buffer,
                         staging->handle, target.handle, 1, &copy);
  } else {
    const iree_hal_fill_region_t edge = {
        .row_length = length, .row_count = 1, .slice_count = 1};
    iree_hal_vulkan_dispatch_fill(syms, command_buffer,
                                  builtins->pipeline_layout,
                                  target.address + offset, pattern, &edge);
  }
}

static void iree_hal_vulkan_record_fill_row(
    const iree_hal_vulkan_device_syms_t* syms, VkCommandBuffer command_buffer,
    const iree_hal_vulkan_builtins_t* builtins,
    iree_hal_vulkan_resolved_buffer_t target, VkDeviceSize length,
    uint32_t pattern, const iree_hal_vulkan_resolved_buffer_t* staging) {
  const iree_hal_vulkan_word_range_t range =
      iree_hal_vulkan_split_words(target.offset, length);
  if (range.body) {
    iree_vkCmdFillBuffer(IREE_VULKAN_DEVICE(syms), command_buffer,
                         target.handle, target.offset + range.head, range.body,
                         pattern);
  }
  if (!range.head && !range.tail) {
    return;
  }
  if (!staging) {
    iree_vkCmdBindPipeline(IREE_VULKAN_DEVICE(syms), command_buffer,
                           VK_PIPELINE_BIND_POINT_COMPUTE, builtins->fill);
  }
  // With no whole word in between, one copy or dispatch covers both edges.
  if (!range.body) {
    iree_hal_vulkan_record_fill_edge(syms, command_buffer, builtins, target, 0,
                                     (uint32_t)length, pattern, staging);
    return;
  }
  if (range.head) {
    iree_hal_vulkan_record_fill_edge(syms, command_buffer, builtins, target, 0,
                                     range.head, pattern, staging);
  }
  if (range.tail) {
    iree_hal_vulkan_record_fill_edge(syms, command_buffer, builtins, target,
                                     length - range.tail, range.tail, pattern,
                                     staging);
  }
}

void iree_hal_vulkan_builtins_record_fill(
    const iree_hal_vulkan_device_syms_t* syms,
    const iree_hal_vulkan_builtins_t* builtins, VkCommandBuffer command_buffer,
    iree_hal_vulkan_resolved_buffer_t target, uint32_t pattern,
    const iree_hal_fill_region_t* region,
    const iree_hal_vulkan_resolved_buffer_t* staging) {
  // A subspan may shift the origin within a word. Every used stride is a
  // multiple of the pattern width, so one rotation works for all rows.
  const uint32_t shift = (uint32_t)(target.offset & 3u) * 8;
  pattern = (pattern << shift) | (pattern >> ((32 - shift) & 31));
  if (iree_hal_transfer_range_is_linear(region->row_length, region->row_count,
                                        region->slice_count,
                                        &region->target_strides)) {
    const VkDeviceSize length =
        region->row_length * region->row_count * region->slice_count;
    iree_hal_vulkan_record_fill_row(syms, command_buffer, builtins, target,
                                    length, pattern, staging);
    return;
  }
  if (!staging) {
    iree_vkCmdBindPipeline(IREE_VULKAN_DEVICE(syms), command_buffer,
                           VK_PIPELINE_BIND_POINT_COMPUTE, builtins->fill);
    iree_hal_vulkan_record_fill_tiles(syms, command_buffer,
                                      builtins->pipeline_layout, target.address,
                                      pattern, region);
    return;
  }
  for (uint64_t z = 0; z < region->slice_count; ++z) {
    for (uint64_t y = 0; y < region->row_count; ++y) {
      iree_hal_vulkan_resolved_buffer_t row = target;
      row.offset += (z ? z * region->target_strides.slice_stride : 0) +
                    (y ? y * region->target_strides.row_stride : 0);
      iree_hal_vulkan_record_fill_row(syms, command_buffer, builtins, row,
                                      region->row_length, pattern, staging);
    }
  }
}

void iree_hal_vulkan_builtins_record_update(
    const iree_hal_vulkan_device_syms_t* syms,
    const iree_hal_vulkan_builtins_t* builtins, VkCommandBuffer command_buffer,
    iree_hal_vulkan_resolved_buffer_t target, const uint8_t* source,
    VkDeviceSize length) {
  const iree_hal_vulkan_word_range_t range =
      iree_hal_vulkan_split_words(target.offset, length);
  if (range.body) {
    static_assert(IREE_HAL_COMMAND_BUFFER_MAX_UPDATE_SIZE <= 65536,
                  "inline updates must fit in vkCmdUpdateBuffer");
    iree_vkCmdUpdateBuffer(IREE_VULKAN_DEVICE(syms), command_buffer,
                           target.handle, target.offset + range.head,
                           range.body, source + range.head);
  }
  if (!range.head && !range.tail) {
    return;
  }
  iree_vkCmdBindPipeline(IREE_VULKAN_DEVICE(syms), command_buffer,
                         VK_PIPELINE_BIND_POINT_COMPUTE, builtins->fill);
  if (range.head) {
    uint32_t word = 0;
    memcpy((uint8_t*)&word + (target.offset & 3u), source, range.head);
    iree_hal_vulkan_record_fill_edge(syms, command_buffer, builtins, target, 0,
                                     range.head, word, NULL);
  }
  if (range.tail) {
    uint32_t word = 0;
    memcpy(&word, source + length - range.tail, range.tail);
    iree_hal_vulkan_record_fill_edge(syms, command_buffer, builtins, target,
                                     length - range.tail, range.tail, word,
                                     NULL);
  }
}
